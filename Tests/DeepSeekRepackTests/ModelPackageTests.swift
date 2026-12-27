import Foundation
import XCTest

@testable import DeepSeekRepack

final class ModelPackageTests: XCTestCase {
  func testCatalogMatchesPinnedInstallationContracts() throws {
    let expected = [
      (ModelKind.deepSeekV4, ModelContract.modelID, ModelContract.revision),
      (.deepSeekV41, DeepSeekV41Contract.modelID, DeepSeekV41Contract.revision),
      (.deepSeekV41_1017, "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "1bae0e1088993b9b82de08f59de5be5a34e42170"),
      (.deepSeekV41_1214, "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522"),
      (.deepSeekV41_1214Uncensored, "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored",
        "7b60ecce700e218b50989e5863c0dc64b075b9a8"),
      (.qwen3_8FlashNext, QwenContract.modelID, QwenContract.revision),
      (.mimoV26FlashRL, MiMoContract.modelID, MiMoContract.revision),
      (.swift1_5Qwen3_8FlashNext, "ukisai/Swift1.5-Qwen3.8-Flash-Next",
        "0bd4fe22431372cdad1979267d3ab45aa7e6150a"),
    ]
    XCTAssertEqual(ModelPackages.descriptors.count, expected.count)
    for (kind, modelID, revision) in expected {
      XCTAssertEqual(kind.descriptor.checkpointModelID, modelID)
      XCTAssertEqual(kind.descriptor.checkpointRevision, revision)
      XCTAssertFalse(ModelPackages.package(for: kind).companions.isEmpty)
      let encoded = try JSONEncoder().encode(kind)
      XCTAssertEqual(try JSONDecoder().decode(String.self, from: encoded), kind.rawValue)
      XCTAssertEqual(try JSONDecoder().decode(ModelKind.self, from: encoded), kind)
    }
    for kind in [ModelKind.qwen3_8FlashNext, .swift1_5Qwen3_8FlashNext] {
      XCTAssertTrue(kind.usesNativeEngine)
      XCTAssertFalse(kind.usesQwenEngine)
      XCTAssertTrue(kind.isQwen)
      XCTAssertNil(ModelKind(rawValue: kind.rawValue + "-native"))
    }
    XCTAssertNil(ModelKind(rawValue: "unregistered-model"))
    XCTAssertThrowsError(try JSONDecoder().decode(ModelKind.self, from: Data("\"unregistered-model\"".utf8)))
  }

  func testCatalogAllowsSharedSchemaButRejectsDuplicateIdentityAndUnsafePaths() throws {
    let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
      .deletingLastPathComponent().appending(path: "Sources/DeepSeekRepack/Resources/ModelPackages.json")
    let original = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    var models = try XCTUnwrap(original["models"] as? [[String: Any]])
    var fourth = models[0]
    fourth["kind"] = "fixture-fourth"
    fourth["apiModelID"] = "fixture-fourth"
    models.append(fourth)
    var catalog = original
    catalog["models"] = models
    XCTAssertEqual(try ModelPackages.decodeDescriptors(JSONSerialization.data(withJSONObject: catalog)).count, models.count)
    let invalidFields: [(String, Any)] = [
      ("kind", "deepseek-v4"), ("directoryName", "../outside"), ("maximumContext", 0),
    ]
    for (field, value) in invalidFields {
      var invalid = models
      invalid[invalid.count - 1][field] = value
      catalog["models"] = invalid
      XCTAssertThrowsError(try ModelPackages.decodeDescriptors(JSONSerialization.data(withJSONObject: catalog)))
    }
  }
}
