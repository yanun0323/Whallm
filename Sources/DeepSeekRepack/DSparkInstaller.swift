import Darwin
import Foundation

typealias DSparkLayout = (files: [PlannedFile], copies: [TensorCopy], descriptor: DSparkDescriptor)

/// The installed model stays usable until its manifest atomically advertises the drafter.
struct DSparkInstaller {
  let source: any CheckpointSource
  private let configPath = "inference/config.json"

  func install(
    at output: URL, manifest: InstalledManifest, progress: RepackProgressHandler?,
    validateConfig: (DSparkConfig) throws -> Void,
    makeLayout: (CheckpointIndex) async throws -> DSparkLayout
  ) async throws -> InstalledManifest {
    let root = output.standardizedFileURL
    let lock = open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
    guard lock >= 0 else { throw RepackError.invalidPlan("cannot open the installed model") }
    defer { close(lock) }
    guard flock(lock, LOCK_EX | LOCK_NB) == 0 else {
      throw RepackError.invalidPlan("another DSpark installation is active")
    }
    try Task.checkCancellation()
    try checkBase(manifest, at: root)
    let stage = root.appendingPathComponent(".dspark-install.partial")
    let draft = root.appendingPathComponent("dspark")
    let stagedDraft = stage.appendingPathComponent("dspark")
    let receipt = stage.appendingPathComponent("repack-receipt.json")
    let configURL = root.appendingPathComponent(configPath)
    let fm = FileManager.default
    try checkDirectories(at: root, paths: ["inference", "dspark", "dspark/experts", stage.lastPathComponent])
    try checkDirectories(at: stage, paths: ["dspark", "dspark/experts"])
    if manifest.dspark != nil {
      for file in manifest.files where file.path.hasPrefix("dspark/") || file.path == configPath {
        try verify(file, at: root)
      }
      if !fm.fileExists(atPath: stagedDraft.path) { cleanReceipt(receipt) }
      return manifest
    }

    // A process may have exited between renaming the verified directory and
    // writing the manifest. Only reclaim a draft with our pending receipt.
    let recovering = fm.fileExists(atPath: draft.path)
    if recovering {
      guard fm.fileExists(atPath: receipt.path),
        !fm.fileExists(atPath: stagedDraft.path)
      else { throw RepackError.destinationExists(draft.path) }
    }

    let config = try await source.data(path: configPath)
    try Task.checkCancellation()
    try validateConfig(JSONDecoder().decode(DSparkConfig.self, from: config))
    let configFile = InstalledFile(path: configPath, size: UInt64(config.count), sha256: sha256(config))
    // V4 can already include this file, even without DSpark. It must agree
    // with the pinned config. Never replace a file covered by the base manifest.
    if let existing = manifest.files.first(where: { $0.path == configPath }), existing != configFile {
      throw RepackError.incompatibleModel("installed DSpark configuration differs from the checkpoint")
    }
    if fm.fileExists(atPath: configURL.path) { try verify(configFile, at: root) }

    let index = try CheckpointIndex.decode(try await source.data(path: "model.safetensors.index.json"))
    let mtp = index.weightMap.filter { $0.key.hasPrefix("mtp.") }
    guard !mtp.isEmpty else { throw RepackError.incompatibleModel("checkpoint has no DSpark tensors") }
    try Task.checkCancellation()
    let layout = try await makeLayout(CheckpointIndex(totalSize: 0, weightMap: mtp))
    try Task.checkCancellation()
    let plan = RepackPlan(
      formatVersion: manifest.formatVersion, modelID: manifest.modelID, revision: manifest.revision,
      layerCount: manifest.layerCount, expertCount: manifest.expertCount,
      selectedExpertCount: manifest.selectedExpertCount, expertBlobSize: manifest.expertBlobSize,
      checkpointTensorBytes: layout.copies.reduce(0) { $0 + $1.length },
      files: layout.files, commonTensors: [], expertRegions: manifest.expertRegions,
      dspark: layout.descriptor, copies: layout.copies, modelKind: manifest.modelKind)
    for path in plan.files.map(\.path) + [receipt.lastPathComponent] {
      let parent = recovering && path.hasPrefix("dspark/") ? root : stage
      let url = try safeFileURL(root: parent, path: path)
      if let attributes = try attributesIfPresent(url),
        attributes[.type] as? FileAttributeType != .typeRegular
          || (attributes[.referenceCount] as? NSNumber)?.intValue != 1 {
        throw RepackError.invalidPlan("unsafe DSpark staging file: \(path)")
      }
    }
    let repacker = Repacker(source: source)
    if recovering {
      try repacker.validateReceipt(at: receipt, plan: plan)
      try fm.moveItem(at: draft, to: stagedDraft)
    }
    let files = try await repacker.stageTensors(
      plan: plan, partial: stage, progress: progress, verifyCopies: true)
    return try publish(
      at: root, manifest: manifest, descriptor: layout.descriptor, files: files,
      config: config, stage: stage)
  }

  /// Publish verified files first. The atomic manifest write commits the installation.
  func publish(
    at root: URL, manifest: InstalledManifest, descriptor: DSparkDescriptor,
    files: [InstalledFile], config: Data, stage: URL
  ) throws -> InstalledManifest {
    let fm = FileManager.default
    let configFile = InstalledFile(path: configPath, size: UInt64(config.count), sha256: sha256(config))
    let configURL = root.appendingPathComponent(configPath)
    let draft = root.appendingPathComponent("dspark")
    let stagedDraft = stage.appendingPathComponent("dspark")
    let updated = manifest.withDSpark(descriptor, files: files + [configFile])
    _ = try ModelPackages.package(for: updated).validate(updated)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(updated)
    try checkBase(manifest, at: root)
    try checkDirectories(at: root, paths: ["inference"])
    try Task.checkCancellation()

    let needsConfig = !fm.fileExists(atPath: configURL.path)
    if needsConfig {
      try fm.createDirectory(at: configURL.deletingLastPathComponent(), withIntermediateDirectories: true)
      let stagedConfig = stage.appendingPathComponent("config.json")
      try config.write(to: stagedConfig, options: .atomic)
      try fm.moveItem(at: stagedConfig, to: configURL)
    }
    do {
      try verify(configFile, at: root)
      try fm.moveItem(at: stagedDraft, to: draft)
      do {
        try data.write(to: root.appendingPathComponent("manifest.json"), options: .atomic)
      } catch {
        try fm.moveItem(at: draft, to: stagedDraft)
        throw error
      }
    } catch {
      if needsConfig { try? fm.removeItem(at: configURL) }
      throw error
    }
    cleanReceipt(stage.appendingPathComponent("repack-receipt.json"))
    return updated
  }

  private func cleanReceipt(_ receipt: URL) {
    // Never recursively remove an existing directory with unknown contents.
    _ = unlink(receipt.path)
    _ = rmdir(receipt.deletingLastPathComponent().path)
  }

  private func checkBase(_ manifest: InstalledManifest, at root: URL) throws {
    guard try InstalledModel.loadManifest(at: root) == manifest else {
      throw RepackError.invalidPlan("installed model changed during DSpark installation")
    }
    for file in manifest.files {
      let url = try safeFileURL(root: root, path: file.path)
      guard try fileSize(url) == file.size else {
        throw RepackError.invalidPlan("installed size mismatch for \(file.path)")
      }
    }
  }

  private func verify(_ file: InstalledFile, at root: URL) throws {
    let url = try safeFileURL(root: root, path: file.path)
    guard try fileSize(url) == file.size, try sha256(url) == file.sha256 else {
      throw RepackError.invalidPlan("DSpark verification failed for \(file.path)")
    }
  }

  private func checkDirectories(at root: URL, paths: [String]) throws {
    for path in paths {
      let url = root.appendingPathComponent(path)
      if let attributes = try attributesIfPresent(url),
        attributes[.type] as? FileAttributeType != .typeDirectory {
        throw RepackError.invalidPlan("unsafe DSpark directory: \(url.path)")
      }
    }
  }

  private func attributesIfPresent(_ url: URL) throws -> [FileAttributeKey: Any]? {
    do { return try FileManager.default.attributesOfItem(atPath: url.path) }
    catch CocoaError.fileReadNoSuchFile { return nil }
  }
}

extension InstalledManifest {
  func withDSpark(_ descriptor: DSparkDescriptor?, files draftFiles: [InstalledFile]) -> InstalledManifest {
    let base = files.filter { !$0.path.hasPrefix("dspark/") && $0.path != "inference/config.json" }
    return InstalledManifest(
      formatVersion: formatVersion, modelID: modelID, revision: revision, layerCount: layerCount,
      expertCount: expertCount, selectedExpertCount: selectedExpertCount, expertBlobSize: expertBlobSize,
      files: base + draftFiles, commonTensors: commonTensors, expertRegions: expertRegions,
      dspark: descriptor, mtp: mtp, modelKind: modelKind, maximumContext: maximumContext,
      expertQuantization: expertQuantization, ngram: ngram, engram: engram)
  }
}
