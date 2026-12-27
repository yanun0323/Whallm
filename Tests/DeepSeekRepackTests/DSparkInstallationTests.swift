import Foundation
import XCTest

@testable import DeepSeekRepack

final class DSparkInstallationTests: XCTestCase {
  func testRejectsIncompatibleDSparkConfigWithoutChangingModel() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: 1))

    do {
      _ = try await DeepSeekV4Checkpoint(source: source).installDSpark(at: fixture.model)
      XCTFail("An incompatible drafter config must be rejected")
    } catch {
      XCTAssertFalse(error is CancellationError)
    }

    XCTAssertEqual(try InstalledModel.loadManifest(at: fixture.model), fixture.manifest)
    XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
    XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.model.appendingPathComponent("dspark").path))
    let reads = await source.readPaths()
    XCTAssertFalse(reads.contains("model.safetensors.index.json"))
  }

  func testMissingBaseFileIsRejectedWithoutFetchingDrafter() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    try FileManager.default.removeItem(at: fixture.model.appendingPathComponent("common.bin"))
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: ModelContract.hiddenSize))

    do {
      _ = try await DeepSeekV4Checkpoint(source: source).installDSpark(at: fixture.model)
      XCTFail("A missing base file must be rejected")
    } catch {
      XCTAssertFalse(error is CancellationError)
    }

    XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
    let reads = await source.readPaths()
    XCTAssertTrue(reads.isEmpty, "The base model should be checked before fetching checkpoint metadata")
  }

  func testCancelledHeaderReadLeavesBaseModelIntactAndOnlyRequestsDrafterShard() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: ModelContract.hiddenSize))

    do {
      _ = try await DeepSeekV4Checkpoint(source: source).installDSpark(at: fixture.model)
      XCTFail("The interrupted header read should cancel installation")
    } catch is CancellationError {
      // Expected.
    } catch {
      XCTFail("Expected cancellation, received \(error)")
    }

    XCTAssertEqual(try InstalledModel.loadManifest(at: fixture.model), fixture.manifest)
    XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
    for file in fixture.manifest.files {
      let url = fixture.model.appendingPathComponent(file.path)
      XCTAssertEqual(try Data(contentsOf: url), Data(file.path.utf8), file.path)
    }
    let reads = await source.readPaths()
    XCTAssertTrue(reads.contains("draft.safetensors"))
    XCTAssertFalse(reads.contains("base.safetensors"))
    XCTAssertFalse(reads.contains("config.json"))
  }

  func testExistingConfigAndBaseChecksumsSurvivePublication() async throws {
    let config = Self.config(hiddenSize: ModelContract.hiddenSize)
    let fixture = try DSparkBaseFixture(config: config)
    defer { fixture.remove() }
    let source = DSparkFixtureSource(config: config)
    let fm = FileManager.default
    let stage = fixture.model.appending(path: ".dspark-install.partial")
    try fm.createDirectory(at: stage.appending(path: "dspark/experts"), withIntermediateDirectories: true)
    let common = Data([7, 8])
    try common.write(to: stage.appending(path: "dspark/common.bin"))
    var draft = [InstalledFile(path: "dspark/common.bin", size: 2, sha256: sha256(common))]
    // ModelContract requires production layer sizes. Sparse stand-ins exercise
    // publication without downloading or hashing gigabytes of expert weights.
    let layerBytes = UInt64(ModelContract.expertCount) * ModelContract.expertBlobSize
    for layer in 0..<3 {
      let path = String(format: "dspark/experts/layer_%02d.bin", layer)
      let url = stage.appending(path: path)
      try Data().write(to: url)
      let handle = try FileHandle(forWritingTo: url)
      try handle.truncate(atOffset: layerBytes)
      try handle.close()
      draft.append(InstalledFile(path: path, size: layerBytes, sha256: "sparse"))
    }

    // A same-size change must never become the new expected main checksum.
    let main = fixture.model.appending(path: "common.bin")
    try Data(repeating: 0, count: "common.bin".utf8.count).write(to: main)
    let result = try DSparkInstaller(source: source).publish(
      at: fixture.model, manifest: fixture.manifest, descriptor: Self.descriptor,
      files: draft, config: config, stage: stage)
    XCTAssertEqual(try InstalledModel.loadManifest(at: fixture.model), result)
    XCTAssertEqual(result.files.count, fixture.manifest.files.count + 4)
    XCTAssertTrue(fixture.manifest.files.allSatisfy(result.files.contains))
    XCTAssertEqual(result.files.filter { $0.path == "inference/config.json" }.count, 1)
    XCTAssertFalse(fm.fileExists(atPath: stage.path))

    try Data([8, 7]).write(to: fixture.model.appending(path: "dspark/common.bin"))
    do {
      _ = try await DeepSeekV4Checkpoint(source: source).installDSpark(at: fixture.model)
      XCTFail("An installed drafter with a changed checksum must be rejected")
    } catch let error as RepackError {
      XCTAssertEqual(error, .invalidPlan("DSpark verification failed for dspark/common.bin"))
    }
    let reads = await source.readPaths()
    XCTAssertTrue(reads.isEmpty)
    _ = try InstalledModel.removeDSpark(at: fixture.model)
    let issues = try InstalledModel.audit(at: fixture.model).issues
    XCTAssertEqual(issues, [InstalledFileIssue(path: "common.bin", kind: .checksumMismatch)])
  }

  func testCancelledTransferResumesOnlyVerifiedDraftRanges() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: ModelContract.hiddenSize))
    let installer = DSparkInstaller(source: source)
    let stage = fixture.model.appending(path: ".dspark-install.partial")
    let destination = "dspark/common.bin"
    let copy = TensorCopy(tensor: "mtp.0.main_proj.weight", sourceFile: "draft.bin",
      sourceOffset: 0, length: 2, destinationFile: destination, destinationOffset: 0)
    let layout: DSparkLayout = ([PlannedFile(path: destination, size: 2)], [copy], Self.descriptor)
    func cancelAfterTransfer(downloaded: UInt64) async throws {
      let task = Task {
        try await installer.install(
          at: fixture.model, manifest: fixture.manifest,
          progress: { progress in
            XCTAssertEqual(progress.totalBytes, 2)
            XCTAssertEqual(progress.downloadedBytes, downloaded)
            withUnsafeCurrentTask { $0?.cancel() }
          }, validateConfig: ModelContract.validate
        ) { _ in layout }
      }
      do {
        _ = try await task.value
        XCTFail("Cancellation must stop publication")
      } catch is CancellationError {}
      XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
      XCTAssertEqual(try Data(contentsOf: stage.appending(path: destination)), Data([7, 8]))
      XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.model.appendingPathExtension("partial").path))
    }

    try await cancelAfterTransfer(downloaded: 2)
    try await cancelAfterTransfer(downloaded: 0)
    // Simulate interruption after the directory rename and before the manifest commit.
    try FileManager.default.moveItem(
      at: stage.appending(path: "dspark"), to: fixture.model.appending(path: "dspark"))
    try await cancelAfterTransfer(downloaded: 0)
    try Data([0, 0]).write(to: stage.appending(path: destination))
    try await cancelAfterTransfer(downloaded: 2)
    let reads = await source.readPaths()
    XCTAssertEqual(reads.filter { $0 == "draft.bin" }.count, 2)
  }

  func testCancellationStopsWritingEvenWhenSourceIgnoresIt() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: ModelContract.hiddenSize))
    let stage = fixture.model.appending(path: ".dspark-install.partial")
    let layout: DSparkLayout = (
      [PlannedFile(path: "dspark/common.bin", size: 20)],
      (0..<10).map { index in
        TensorCopy(tensor: "mtp.\(index)", sourceFile: "chunk-\(index)", sourceOffset: 0,
          length: 2, destinationFile: "dspark/common.bin", destinationOffset: UInt64(2 * index))
      }, Self.descriptor)
    let task = Task {
      try await DSparkInstaller(source: source).install(
        at: fixture.model, manifest: fixture.manifest, progress: { progress in
          XCTAssertEqual(progress.totalBytes, 20)
          XCTAssertEqual(progress.copiedBytes, 2)
          withUnsafeCurrentTask { $0?.cancel() }
        }, validateConfig: ModelContract.validate
      ) { _ in layout }
    }
    do {
      _ = try await task.value
      XCTFail("A cancelled installation must stop writing further chunks")
    } catch is CancellationError {}
    let partial = try Data(contentsOf: stage.appending(path: "dspark/common.bin"))
    XCTAssertEqual(partial.filter { $0 != 0 }.count, 2)
    XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
  }

  func testRefusesSymlinkedStagingDirectory() async throws {
    let fixture = try DSparkBaseFixture()
    defer { fixture.remove() }
    try FileManager.default.createSymbolicLink(
      at: fixture.model.appending(path: ".dspark-install.partial"), withDestinationURL: fixture.parent)
    let source = DSparkFixtureSource(config: Self.config(hiddenSize: ModelContract.hiddenSize))
    do {
      _ = try await DeepSeekV4Checkpoint(source: source).installDSpark(at: fixture.model)
      XCTFail("The staging directory must be local to the installation")
    } catch RepackError.invalidPlan {}
    let reads = await source.readPaths()
    XCTAssertTrue(reads.isEmpty)
    XCTAssertEqual(try Data(contentsOf: fixture.manifestURL), fixture.manifestData)
  }

  private static var descriptor: DSparkDescriptor {
    DSparkDescriptor(
      layerCount: 3, blockSize: 5, noiseTokenID: 128799, targetLayerIDs: [40, 41, 42],
      markovRank: 256, commonTensors: [
        InstalledTensor(name: "mtp.0.main_proj.weight", dtype: "BF16", shape: [1], offset: 0, length: 2)
      ])
  }

  private static func config(hiddenSize: Int) -> Data {
    Data("""
      {"dim": \(hiddenSize), "n_mtp_layers": 3, "dspark_block_size": 5,
       "dspark_noise_token_id": 128799, "dspark_target_layer_ids": [40, 41, 42],
       "dspark_markov_rank": 256}
      """.utf8)
  }
}

private actor DSparkFixtureSource: CheckpointSource {
  let config: Data
  private var reads: [String] = []

  init(config: Data) { self.config = config }

  func data(path: String) async throws -> Data {
    reads.append(path)
    switch path {
    case "inference/config.json": return config
    case "model.safetensors.index.json":
      return Data("""
        {"metadata":{"total_size":8},"weight_map":{
          "layers.0.ffn.experts.0.w1.weight":"base.safetensors",
          "mtp.0.main_proj.weight":"draft.safetensors"}}
        """.utf8)
    default: throw RepackError.badResponse("unexpected fixture request \(path)")
    }
  }

  func data(path: String, range: Range<UInt64>) async throws -> Data {
    reads.append(path)
    if path == "draft.bin" || path.hasPrefix("chunk-"), range == 0..<2 { return Data([7, 8]) }
    throw CancellationError()
  }

  func readPaths() -> [String] { reads }
}

private struct DSparkBaseFixture {
  let parent: URL
  let model: URL
  let manifestURL: URL
  let manifest: InstalledManifest
  let manifestData: Data

  init(config: Data? = nil) throws {
    let fileManager = FileManager.default
    parent = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    model = parent.appendingPathComponent("model.dsv4")
    manifestURL = model.appendingPathComponent("manifest.json")
    try fileManager.createDirectory(at: model, withIntermediateDirectories: true)
    let paths = ["common.bin"] + ModelContract.companionPaths.filter {
      config != nil || $0 != "inference/config.json"
    }
      + (0..<ModelContract.layerCount).map { String(format: "experts/layer_%02d.bin", $0) }
    var files: [InstalledFile] = []
    for path in paths {
      let data = try path == "inference/config.json" ? XCTUnwrap(config) : Data(path.utf8)
      let url = model.appendingPathComponent(path)
      try fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
      try data.write(to: url)
      files.append(InstalledFile(path: path, size: UInt64(data.count), sha256: sha256(data)))
    }
    manifest = InstalledManifest(
      formatVersion: 1, modelID: ModelContract.modelID, revision: ModelContract.revision,
      layerCount: ModelContract.layerCount, expertCount: ModelContract.expertCount,
      selectedExpertCount: ModelContract.selectedExpertCount, expertBlobSize: ModelContract.expertBlobSize,
      files: files, commonTensors: [InstalledTensor(name: "embed.weight", dtype: "I8", shape: [1], offset: 0, length: 1)],
      expertRegions: ModelContract.expertRegions)
    manifestData = try JSONEncoder().encode(manifest)
    try manifestData.write(to: manifestURL)
  }

  func remove() { try? FileManager.default.removeItem(at: parent) }
}
