import Foundation

/// Tencent Hy4-flash from the pinned nace-ai MLX 4-bit quantization.
///
/// The App repacks byte ranges only. Routed experts become one contiguous
/// affine-4-bit blob per expert; Engram tables, the vision tower and the
/// remaining text tensors are copied unchanged. The DFly2 drafter is not
/// installed: no runtime uses it yet.
struct Hy4Package: ModelPackage {
  let verifiesInstallation = false
  let installationLabel: String? = nil
  var companions: [CompanionFile] { Hy4Contract.companions }
  func installedBytes() async throws -> UInt64 {
    try await makeRepackPlan().installedBytes + Hy4Contract.companionBytes
  }
  func makeRepackPlan() async throws -> RepackPlan { try await Hy4Checkpoint().makeRepackPlan() }
  func repack(plan: RepackPlan, to output: URL, progress: RepackProgressHandler?) async throws
    -> InstalledManifest
  { try await Hy4Checkpoint().repack(plan: plan, to: output, progress: progress) }
  func install(to output: URL, progress: RepackProgressHandler?) async throws -> InstalledManifest {
    try await Hy4Checkpoint().repack(to: output, progress: progress)
  }
  func repair(at output: URL, invalidFiles: Set<String>, progress: RepackProgressHandler?)
    async throws -> InstalledManifest
  { try await Hy4Checkpoint().repair(at: output, invalidFiles: invalidFiles, progress: progress) }
  func validate(_ manifest: InstalledManifest) throws -> InstalledManifest {
    try Hy4Contract.validate(manifest)
  }
}

enum Hy4Contract {
  static let modelID = "nace-ai/Hy4-flash-MLX-4bit"
  static let revision = "5f41b03efbd7b2c8ac82ae31834424770bb44d51"
  static let formatVersion = 5
  static let backboneLayerCount = 42
  /// Expert-cache layers. Backbone layer 0 is dense; expert layer `i` is backbone layer `i + 1`.
  static let layerCount = 41
  static let expertCount = 512
  static let selectedExpertCount = 16
  static let hiddenSize = 3_072
  static let latentSize = 1_536
  static let expertIntermediateSize = 1_536
  static let maximumContext = 1_048_576
  static let groupSize = 64
  static let commonAlignment: UInt64 = 256
  static let quantization = ExpertQuantizationDescriptor(
    mode: "affine", bits: 4, groupSize: groupSize, conversionVersion: 0)
  /// Zero-based backbone layers; the checkpoint config lists them one-based.
  static let engramLayers = [1, 11, 21, 31]
  static let engramRows = [164_994_380, 164_999_008, 165_004_086, 165_008_942]
  static let engramDimension = 96
  static let engramGroupSize = 32
  static let visionFile = "vision/model.safetensors"
  static let visionSource = "model-vit.safetensors"
  static let visionTensorCount = 441
  static let companions = [
    CompanionFile(source: "config.json", destination: "config.json"),
    CompanionFile(source: "generation_config.json", destination: "generation_config.json"),
    CompanionFile(source: "processor_config.json", destination: "processor_config.json"),
    CompanionFile(source: "tokenizer.json", destination: "tokenizer/tokenizer.json"),
    CompanionFile(source: "tokenizer_config.json", destination: "tokenizer/tokenizer_config.json"),
    CompanionFile(source: "chat_template.jinja", destination: "tokenizer/chat_template.jinja"),
    CompanionFile(source: "LICENSE", destination: "LICENSE"),
    CompanionFile(source: "MODIFICATIONS.md", destination: "MODIFICATIONS.md"),
  ]
  static let companionPaths = companions.map(\.destination)
  /// Pinned companion sizes at `revision`, for the storage estimate before download.
  static let companionBytes: UInt64 =
    190_502 + 189 + 1_634 + 9_359_191 + 1_277 + 17_250 + 13_942 + 1_432

  static let projections = ["gate_proj", "up_proj", "down_proj"]
  /// Weights, then scales, then biases: gate and up are adjacent in each so
  /// one fused `gate_up` matmul can read them.
  static let expertRegions: [ExpertRegion] = {
    var offset: UInt64 = 0
    var regions: [ExpertRegion] = []
    for (suffix, dtype, columns, size) in [
      ("weight", "U32", expertIntermediateSize * 4 / 32, UInt64(4)),
      ("scales", "BF16", expertIntermediateSize / groupSize, UInt64(2)),
      ("biases", "BF16", expertIntermediateSize / groupSize, UInt64(2)),
    ] {
      for projection in projections {
        let length = UInt64(latentSize * columns) * size
        regions.append(ExpertRegion(
          name: "\(projection).\(suffix)", dtype: dtype, shape: [latentSize, columns],
          offset: offset, length: length))
        offset += length
      }
    }
    return regions
  }()
  static let expertBlobSize = expertRegions.reduce(0) { $0 + $1.length }

  static func expertLayerPath(_ layer: Int) -> String {
    String(format: "experts/layer_%02d.bin", layer)
  }

  static func engramPath(_ layer: Int, _ part: String) -> String {
    String(format: "engram/layer_%02d.%@.bin", layer, part)
  }

  static func engramParts(rows: Int) -> [(part: String, dtype: String, shape: [Int], length: UInt64)] {
    let packed = engramDimension * 4 / 32
    let groups = engramDimension / engramGroupSize
    return [
      ("weight", "U32", [rows, packed], UInt64(rows * packed * 4)),
      ("scales", "BF16", [rows, groups], UInt64(rows * groups * 2)),
      ("biases", "BF16", [rows, groups], UInt64(rows * groups * 2)),
    ]
  }

  static func isExpert(_ name: String) -> Bool { name.contains(".mlp.switch_mlp.") }
  static func isEngramTable(_ name: String) -> Bool {
    name.contains(".engram_layer.multi_head_embedding.embedding.")
  }
  static func isVision(_ name: String) -> Bool { name.hasPrefix("vit.") }
  static func isDFly(_ name: String) -> Bool { name.hasPrefix("model.dfly_layers.") }
  static func isTextCommon(_ name: String) -> Bool {
    (name.hasPrefix("model.layers.") || name.hasPrefix("lm_head.")
      || name.hasPrefix("model.embed_tokens.") || name.hasPrefix("model.hc_head.")
      || name == "model.norm.weight")
      && !isExpert(name) && !isEngramTable(name)
  }

  static func validate(_ config: Hy4Config) throws {
    let text = config.textConfig
    let actual: [(String, String, String)] = [
      ("architecture", config.architectures.joined(separator: ","), "HYV4FlashForConditionalGeneration"),
      ("model_type", config.modelType, "hy_v4_flash"),
      ("text_config.model_type", text.modelType, "hy_v4_flash"),
      ("hidden_size", String(text.hiddenSize), String(hiddenSize)),
      ("num_hidden_layers", String(text.hiddenLayerCount), String(backboneLayerCount)),
      ("n_routed_experts", String(text.routedExpertCount), String(expertCount)),
      ("num_experts_per_tok", String(text.selectedExpertCount), String(selectedExpertCount)),
      ("moe_intermediate_size", String(text.moeIntermediateSize), String(expertIntermediateSize)),
      ("routed_expert_hidden_size", String(text.routedExpertHiddenSize), String(latentSize)),
      ("max_position_embeddings", String(text.maximumContext), String(maximumContext)),
      ("engram_layer_ids", text.engramLayers.map(String.init).joined(separator: ","),
        engramLayers.map { String($0 + 1) }.joined(separator: ",")),
      ("quantization.mode", config.quantization.mode, quantization.mode),
      ("quantization.bits", String(config.quantization.bits), String(quantization.bits)),
      ("quantization.group_size", String(config.quantization.groupSize), String(groupSize)),
    ]
    if let mismatch = actual.first(where: { $0.1 != $0.2 }) {
      throw RepackError.incompatibleModel("\(mismatch.0) is \(mismatch.1); expected \(mismatch.2)")
    }
  }

  static func validate(_ plan: RepackPlan) throws {
    guard plan.formatVersion == formatVersion, plan.modelKind == .hy4Flash,
      plan.modelID == modelID, plan.revision == revision,
      plan.layerCount == layerCount, plan.expertCount == expertCount,
      plan.selectedExpertCount == selectedExpertCount,
      plan.expertBlobSize == expertBlobSize, plan.expertRegions == expertRegions,
      plan.maximumContext == maximumContext, plan.expertQuantization == quantization,
      plan.dspark == nil, plan.ngram == nil, plan.engram == nil, plan.expertConversions == nil
    else {
      throw RepackError.incompatibleModel("repack plan does not match the pinned Hy4-flash contract")
    }
    try validateFiles(plan.files.map { ($0.path, $0.size) }, includesCompanions: false)
  }

  static func validate(_ manifest: InstalledManifest) throws -> InstalledManifest {
    guard manifest.formatVersion == formatVersion, manifest.modelKind == .hy4Flash,
      manifest.modelID == modelID, manifest.revision == revision,
      manifest.layerCount == layerCount, manifest.expertCount == expertCount,
      manifest.selectedExpertCount == selectedExpertCount,
      manifest.expertBlobSize == expertBlobSize, manifest.expertRegions == expertRegions,
      manifest.maximumContext == maximumContext, manifest.expertQuantization == quantization,
      manifest.dspark == nil, manifest.mtp == nil, manifest.ngram == nil, manifest.engram == nil
    else {
      throw RepackError.incompatibleModel(
        "installed manifest does not match the pinned Hy4-flash contract")
    }
    try validateFiles(manifest.files.map { ($0.path, $0.size) }, includesCompanions: true)
    let commonSize = manifest.files.first { $0.path == "common.bin" }!.size
    var names = Set<String>()
    for tensor in manifest.commonTensors {
      guard names.insert(tensor.name).inserted, isTextCommon(tensor.name),
        tensor.offset <= commonSize, tensor.length <= commonSize - tensor.offset
      else { throw RepackError.invalidPlan("invalid Hy4-flash common tensor \(tensor.name)") }
    }
    guard !names.isEmpty else { throw RepackError.invalidPlan("Hy4-flash has no common tensors") }
    return manifest
  }

  private static func validateFiles(_ files: [(String, UInt64)], includesCompanions: Bool) throws {
    let paths = files.map(\.0)
    var required: Set<String> = ["common.bin", visionFile]
    required.formUnion((0..<layerCount).map(expertLayerPath))
    for (layer, rows) in zip(engramLayers, engramRows) {
      required.formUnion(engramParts(rows: rows).map { engramPath(layer, $0.part) })
    }
    if includesCompanions { required.formUnion(companionPaths) }
    guard Set(paths) == required, Set(paths).count == paths.count else {
      throw RepackError.invalidPlan("Hy4-flash files do not match the pinned layout")
    }
    let sizes = Dictionary(uniqueKeysWithValues: files)
    for layer in 0..<layerCount
    where sizes[expertLayerPath(layer)] != UInt64(expertCount) * expertBlobSize {
      throw RepackError.invalidPlan("Hy4-flash expert layer has an invalid size")
    }
    for (layer, rows) in zip(engramLayers, engramRows) {
      for part in engramParts(rows: rows) where sizes[engramPath(layer, part.part)] != part.length {
        throw RepackError.invalidPlan("Hy4-flash Engram table has an invalid size")
      }
    }
    guard (sizes["common.bin"] ?? 0) > 0, (sizes[visionFile] ?? 0) > 0 else {
      throw RepackError.invalidPlan("Hy4-flash common or vision file is empty")
    }
  }
}

struct Hy4Config: Decodable, Sendable {
  struct TextConfig: Decodable, Sendable {
    let modelType: String
    let hiddenSize: Int
    let hiddenLayerCount: Int
    let routedExpertCount: Int
    let selectedExpertCount: Int
    let moeIntermediateSize: Int
    let routedExpertHiddenSize: Int
    let maximumContext: Int
    let engramLayers: [Int]

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenSize = "hidden_size"
      case hiddenLayerCount = "num_hidden_layers"
      case routedExpertCount = "n_routed_experts"
      case selectedExpertCount = "num_experts_per_tok"
      case moeIntermediateSize = "moe_intermediate_size"
      case routedExpertHiddenSize = "routed_expert_hidden_size"
      case maximumContext = "max_position_embeddings"
      case engramLayers = "engram_layer_ids"
    }
  }

  struct Quantization: Decodable, Sendable {
    let mode: String
    let bits: Int
    let groupSize: Int

    enum CodingKeys: String, CodingKey {
      case mode, bits
      case groupSize = "group_size"
    }
  }

  let architectures: [String]
  let modelType: String
  let textConfig: TextConfig
  let quantization: Quantization

  enum CodingKeys: String, CodingKey {
    case architectures
    case modelType = "model_type"
    case textConfig = "text_config"
    case quantization
  }
}

enum Hy4Planner {
  /// `fileSizes` are the complete safetensors file sizes derived from their headers.
  static func makePlan(index: CheckpointIndex, tensors: [String: SafeTensor],
    fileSizes: [String: UInt64]) throws -> RepackPlan
  {
    guard Set(index.weightMap.keys) == Set(tensors.keys) else {
      throw RepackError.invalidPlan("checkpoint tensor table does not match the index")
    }
    if let unexpected = tensors.keys.filter({ name in
      !Hy4Contract.isExpert(name) && !Hy4Contract.isEngramTable(name)
        && !Hy4Contract.isVision(name) && !Hy4Contract.isDFly(name)
        && !Hy4Contract.isTextCommon(name)
    }).sorted().first {
      throw RepackError.invalidPlan("unexpected Hy4-flash tensor family \(unexpected)")
    }

    var copies: [TensorCopy] = []
    var files: [PlannedFile] = []
    let expected = Set((1...Hy4Contract.layerCount).flatMap { layer in
      Hy4Contract.expertRegions.map { "model.layers.\(layer).mlp.switch_mlp.\($0.name)" }
    })
    guard Set(tensors.keys.filter(Hy4Contract.isExpert)) == expected else {
      throw RepackError.invalidPlan("Hy4-flash routed expert tensors are incomplete")
    }
    for layer in 0..<Hy4Contract.layerCount {
      let path = Hy4Contract.expertLayerPath(layer)
      files.append(PlannedFile(path: path,
        size: UInt64(Hy4Contract.expertCount) * Hy4Contract.expertBlobSize))
      for region in Hy4Contract.expertRegions {
        let name = "model.layers.\(layer + 1).mlp.switch_mlp.\(region.name)"
        guard let tensor = tensors[name], tensor.dtype == region.dtype,
          tensor.shape == [Hy4Contract.expertCount] + region.shape,
          tensor.length == UInt64(Hy4Contract.expertCount) * region.length
        else { throw RepackError.invalidPlan("invalid Hy4-flash expert tensor \(name)") }
        for expert in 0..<Hy4Contract.expertCount {
          copies.append(TensorCopy(
            tensor: "\(name)[\(expert)]", sourceFile: tensor.sourceFile,
            sourceOffset: tensor.sourceOffset + UInt64(expert) * region.length,
            length: region.length, destinationFile: path,
            destinationOffset: UInt64(expert) * Hy4Contract.expertBlobSize + region.offset))
        }
      }
    }

    for (layer, rows) in zip(Hy4Contract.engramLayers, Hy4Contract.engramRows) {
      for part in Hy4Contract.engramParts(rows: rows) {
        let name = "model.layers.\(layer).engram_layer.multi_head_embedding.embedding.\(part.part)"
        guard let tensor = tensors[name], tensor.dtype == part.dtype, tensor.shape == part.shape,
          tensor.length == part.length
        else { throw RepackError.invalidPlan("invalid Hy4-flash Engram tensor \(name)") }
        let path = Hy4Contract.engramPath(layer, part.part)
        copies.append(TensorCopy(tensor: name, sourceFile: tensor.sourceFile,
          sourceOffset: tensor.sourceOffset, length: tensor.length,
          destinationFile: path, destinationOffset: 0))
        files.append(PlannedFile(path: path, size: tensor.length))
      }
    }
    guard tensors.keys.filter(Hy4Contract.isEngramTable).count == 3 * Hy4Contract.engramLayers.count
    else { throw RepackError.invalidPlan("unexpected Hy4-flash Engram tables") }

    // The vision tower stays one safetensors file: text inference never loads it.
    let vision = tensors.values.filter { Hy4Contract.isVision($0.name) }
    guard vision.count == Hy4Contract.visionTensorCount,
      vision.allSatisfy({ $0.sourceFile == Hy4Contract.visionSource && $0.dtype == "BF16" }),
      Set(index.weightMap.filter { $0.value == Hy4Contract.visionSource }.keys)
        == Set(vision.map(\.name)),
      let visionSize = fileSizes[Hy4Contract.visionSource]
    else { throw RepackError.invalidPlan("Hy4-flash vision tower does not match the pinned layout") }
    copies.append(TensorCopy(tensor: Hy4Contract.visionSource, sourceFile: Hy4Contract.visionSource,
      sourceOffset: 0, length: visionSize, destinationFile: Hy4Contract.visionFile,
      destinationOffset: 0))
    files.append(PlannedFile(path: Hy4Contract.visionFile, size: visionSize))

    var commonTensors: [InstalledTensor] = []
    var offset: UInt64 = 0
    for tensor in tensors.values.sorted(by: { $0.name < $1.name })
    where Hy4Contract.isTextCommon(tensor.name) {
      offset = aligned(offset, to: Hy4Contract.commonAlignment)
      commonTensors.append(InstalledTensor(name: tensor.name, dtype: tensor.dtype,
        shape: tensor.shape, offset: offset, length: tensor.length))
      copies.append(TensorCopy(tensor: tensor.name, sourceFile: tensor.sourceFile,
        sourceOffset: tensor.sourceOffset, length: tensor.length,
        destinationFile: "common.bin", destinationOffset: offset))
      offset += tensor.length
    }
    guard !commonTensors.isEmpty else {
      throw RepackError.invalidPlan("Hy4-flash checkpoint has no text common tensors")
    }
    files.insert(PlannedFile(path: "common.bin", size: offset), at: 0)

    return RepackPlan(
      formatVersion: Hy4Contract.formatVersion,
      modelID: Hy4Contract.modelID,
      revision: Hy4Contract.revision,
      layerCount: Hy4Contract.layerCount,
      expertCount: Hy4Contract.expertCount,
      selectedExpertCount: Hy4Contract.selectedExpertCount,
      expertBlobSize: Hy4Contract.expertBlobSize,
      checkpointTensorBytes: copies.reduce(UInt64(0)) { $0 + $1.length },
      files: files,
      commonTensors: commonTensors,
      expertRegions: Hy4Contract.expertRegions,
      copies: copies,
      modelKind: .hy4Flash,
      maximumContext: Hy4Contract.maximumContext,
      expertQuantization: Hy4Contract.quantization)
  }
}

public struct Hy4Checkpoint: Sendable {
  private let source: any CheckpointSource

  public init() {
    source = HuggingFaceSource(modelID: Hy4Contract.modelID, revision: Hy4Contract.revision)
  }

  init(source: any CheckpointSource) {
    self.source = source
  }

  public func makeRepackPlan() async throws -> RepackPlan {
    let config: Hy4Config
    do {
      config = try JSONDecoder().decode(Hy4Config.self, from: try await source.data(path: "config.json"))
    } catch let error as RepackError {
      throw error
    } catch {
      throw RepackError.incompatibleModel("cannot decode Hy4-flash model config: \(error)")
    }
    try Hy4Contract.validate(config)
    let index = try CheckpointIndex.decode(
      try await source.data(path: "model.safetensors.index.json"))
    let (tensors, sizes) = try await readTensors(index: index)
    return try Hy4Planner.makePlan(index: index, tensors: tensors, fileSizes: sizes)
  }

  public func repack(to output: URL, progress: RepackProgressHandler? = nil) async throws
    -> InstalledManifest
  {
    try await repack(plan: try await makeRepackPlan(), to: output, progress: progress)
  }

  public func repack(plan: RepackPlan, to output: URL, progress: RepackProgressHandler? = nil)
    async throws -> InstalledManifest
  {
    try Hy4Contract.validate(plan)
    return try Hy4Contract.validate(
      try await Repacker(source: source).run(plan: plan, output: output, progress: progress))
  }

  public func repair(at output: URL, invalidFiles: Set<String>,
    progress: RepackProgressHandler? = nil) async throws -> InstalledManifest
  {
    try await Repacker(source: source).repair(plan: try await makeRepackPlan(), output: output,
      invalidFiles: invalidFiles, progress: progress)
  }

  private func readTensors(index: CheckpointIndex) async throws
    -> ([String: SafeTensor], [String: UInt64])
  {
    var tensors: [String: SafeTensor] = [:]
    var sizes: [String: UInt64] = [:]
    tensors.reserveCapacity(index.weightMap.count)
    for shard in Set(index.weightMap.values).sorted() {
      let headerLength = try littleEndianUInt64(try await source.data(path: shard, range: 0..<8))
      guard headerLength > 1, headerLength <= 64 * 1_024 * 1_024 else {
        throw RepackError.invalidSafeTensors("invalid header length \(headerLength) in \(shard)")
      }
      let header = try SafeTensorsHeader.decode(
        try await source.data(path: shard, range: 8..<(8 + headerLength)))
      let base = 8 + headerLength
      // Safetensors data regions are dense; their end is the file size.
      let entries = header.entries.values.sorted { $0.dataStart < $1.dataStart }
      var end: UInt64 = 0
      for entry in entries {
        guard entry.dataStart == end else {
          throw RepackError.invalidSafeTensors("\(shard) has a gap or overlap in its data")
        }
        end = entry.dataEnd
      }
      sizes[shard] = base + end
      for (name, entry) in header.entries {
        guard index.weightMap[name] == shard else {
          throw RepackError.invalidIndex("\(shard) contains unindexed tensor \(name)")
        }
        tensors[name] = SafeTensor(name: name, sourceFile: shard, dtype: entry.dtype,
          shape: entry.shape, sourceOffset: base + entry.dataStart,
          length: entry.dataEnd - entry.dataStart)
      }
    }
    for (name, shard) in index.weightMap where tensors[name] == nil {
      throw RepackError.invalidIndex("index tensor \(name) is missing from \(shard)")
    }
    return (tensors, sizes)
  }
}
