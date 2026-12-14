import Foundation
import XCTest

@testable import DeepSeekRepack

final class Hy4PackageTests: XCTestCase {
  func testExpertBlobKeepsGateAndUpAdjacentInEveryPart() {
    XCTAssertEqual(Hy4Contract.expertBlobSize, 3_981_312)
    let regions = Dictionary(uniqueKeysWithValues: Hy4Contract.expertRegions.map { ($0.name, $0) })
    for part in ["weight", "scales", "biases"] {
      let gate = regions["gate_proj.\(part)"]!
      XCTAssertEqual(regions["up_proj.\(part)"]!.offset, gate.offset + gate.length)
    }
    XCTAssertEqual(regions["gate_proj.weight"]!.shape, [1_536, 192])
    XCTAssertEqual(regions["down_proj.scales"]!.shape, [1_536, 24])
    XCTAssertEqual(Hy4Contract.expertRegions.last!.offset + Hy4Contract.expertRegions.last!.length,
      Hy4Contract.expertBlobSize)
  }

  func testPlannerRepacksExpertsAndCopiesOtherFamiliesUnchanged() throws {
    let (index, tensors, sizes) = fixture()
    let plan = try Hy4Planner.makePlan(index: index, tensors: tensors, fileSizes: sizes)
    try Hy4Contract.validate(plan)
    XCTAssertEqual(plan.modelKind, .hy4Flash)
    XCTAssertEqual(plan.files.count, 1 + 41 + 12 + 1)

    let source = try XCTUnwrap(tensors["model.layers.1.mlp.switch_mlp.up_proj.weight"])
    let region = try XCTUnwrap(Hy4Contract.expertRegions.first { $0.name == "up_proj.weight" })
    let copy = try XCTUnwrap(plan.copies.first { $0.tensor == "model.layers.1.mlp.switch_mlp.up_proj.weight[3]" })
    XCTAssertEqual(copy.destinationFile, "experts/layer_00.bin")
    XCTAssertEqual(copy.sourceOffset, source.sourceOffset + 3 * region.length)
    XCTAssertEqual(copy.destinationOffset, 3 * Hy4Contract.expertBlobSize + region.offset)

    let vision = try XCTUnwrap(plan.copies.first { $0.destinationFile == Hy4Contract.visionFile })
    XCTAssertEqual(vision.sourceOffset, 0)
    XCTAssertEqual(vision.length, sizes[Hy4Contract.visionSource])
    XCTAssertFalse(plan.copies.contains { $0.tensor.hasPrefix("model.dfly_layers.") })
    XCTAssertEqual(Set(plan.commonTensors.map(\.name)),
      ["lm_head.weight", "model.norm.weight", "model.layers.1.engram_layer.lookup_table"])
    XCTAssertTrue(plan.commonTensors.allSatisfy { $0.offset % 256 == 0 })
  }

  func testPlannerRejectsWrongExpertQuantizationAndUnknownFamilies() {
    var (index, tensors, sizes) = fixture()
    let name = "model.layers.7.mlp.switch_mlp.down_proj.scales"
    let original = tensors[name]!
    tensors[name] = SafeTensor(name: name, sourceFile: original.sourceFile, dtype: "BF16",
      shape: [512, 1_536, 48], sourceOffset: original.sourceOffset, length: original.length * 2)
    XCTAssertThrowsError(try Hy4Planner.makePlan(index: index, tensors: tensors, fileSizes: sizes))

    (index, tensors, sizes) = fixture()
    tensors["model.unknown.weight"] = SafeTensor(name: "model.unknown.weight",
      sourceFile: "model-00001-of-00002.safetensors", dtype: "BF16", shape: [1],
      sourceOffset: 0, length: 2)
    var weightMap = index.weightMap
    weightMap["model.unknown.weight"] = "model-00001-of-00002.safetensors"
    XCTAssertThrowsError(try Hy4Planner.makePlan(
      index: CheckpointIndex(totalSize: index.totalSize, weightMap: weightMap),
      tensors: tensors, fileSizes: sizes))
  }

  func testInstalledManifestRequiresVisionEngramAndLicense() throws {
    let (index, tensors, sizes) = fixture()
    let plan = try Hy4Planner.makePlan(index: index, tensors: tensors, fileSizes: sizes)
    func manifest(omitting omitted: String?) -> InstalledManifest {
      let files = (plan.files.map { ($0.path, $0.size) }
        + Hy4Contract.companionPaths.map { ($0, UInt64(1)) })
        .filter { $0.0 != omitted }
        .map { InstalledFile(path: $0.0, size: $0.1, sha256: String(repeating: "0", count: 64)) }
      return InstalledManifest(formatVersion: 5, modelID: Hy4Contract.modelID,
        revision: Hy4Contract.revision, layerCount: 41, expertCount: 512, selectedExpertCount: 16,
        expertBlobSize: Hy4Contract.expertBlobSize, files: files, commonTensors: plan.commonTensors,
        expertRegions: Hy4Contract.expertRegions, modelKind: .hy4Flash,
        maximumContext: 1_048_576, expertQuantization: Hy4Contract.quantization)
    }
    XCTAssertNoThrow(try Hy4Contract.validate(manifest(omitting: nil)))
    for path in [Hy4Contract.visionFile, "engram/layer_31.biases.bin", "LICENSE",
      "tokenizer/chat_template.jinja", "experts/layer_40.bin"] {
      XCTAssertThrowsError(try Hy4Contract.validate(manifest(omitting: path)), path)
    }
    XCTAssertTrue(ModelKind.hy4Flash.descriptor.supports("imageInput"))
    XCTAssertTrue(ModelKind.hy4Flash.descriptor.supports("batchedExpertPrefill"))
    XCTAssertTrue(ModelKind.hy4Flash.descriptor.supports("readyExpertDecode"))
    XCTAssertEqual(ModelKind.hy4Flash.descriptor.prefillThreshold, 160)
    XCTAssertFalse(ModelKind.hy4Flash.usesNativeEngine)
  }

  func testOptionalInstalledModel() throws {
    guard let path = ProcessInfo.processInfo.environment["WHALLM_HY4_MODEL"] else {
      throw XCTSkip("Set WHALLM_HY4_MODEL to validate an installed Hy4-flash model")
    }
    let manifest = try Hy4Contract.validate(InstalledModel.loadManifest(at: URL(fileURLWithPath: path)))
    XCTAssertEqual(manifest.files.count, 1 + 41 + 12 + 1 + Hy4Contract.companionPaths.count)
  }

  private func fixture() -> (CheckpointIndex, [String: SafeTensor], [String: UInt64]) {
    var tensors: [String: SafeTensor] = [:]
    var offsets: [String: UInt64] = [:]
    func add(_ name: String, _ file: String, _ dtype: String, _ shape: [Int]) {
      let size: UInt64 = ["U32": 4, "I32": 4, "F32": 4, "BF16": 2][dtype]!
      let length = shape.reduce(size) { $0 * UInt64($1) }
      let offset = offsets[file, default: 64]
      tensors[name] = SafeTensor(name: name, sourceFile: file, dtype: dtype, shape: shape,
        sourceOffset: offset, length: length)
      offsets[file] = offset + length
    }
    for layer in 1...41 {
      let file = String(format: "model-experts-L%02d.safetensors", layer)
      for region in Hy4Contract.expertRegions {
        add("model.layers.\(layer).mlp.switch_mlp.\(region.name)", file, region.dtype,
          [512] + region.shape)
      }
    }
    for (layer, rows) in zip(Hy4Contract.engramLayers, Hy4Contract.engramRows) {
      let file = String(format: "model-engram-L%02d.safetensors", layer)
      for part in Hy4Contract.engramParts(rows: rows) {
        add("model.layers.\(layer).engram_layer.multi_head_embedding.embedding.\(part.part)",
          file, part.dtype, part.shape)
      }
    }
    add("model.layers.1.engram_layer.lookup_table", "model-engram-L01.safetensors", "I32", [120_818])
    for i in 0..<441 { add("vit.fixture.\(i)", "model-vit.safetensors", "BF16", [4]) }
    add("model.dfly_layers.final_norm.weight", "model-dfly.safetensors", "BF16", [3_072])
    add("lm_head.weight", "model-00001-of-00002.safetensors", "U32", [16, 8])
    add("model.norm.weight", "model-00002-of-00002.safetensors", "BF16", [3_072])
    let index = CheckpointIndex(totalSize: 0,
      weightMap: tensors.mapValues(\.sourceFile))
    return (index, tensors, offsets)
  }
}
