import DeepSeekRepack
import Foundation
import XCTest
@testable import DeepSeekV4SSDApp

final class DSparkSizeTests: XCTestCase {
  @MainActor
  func testFailureAllowsRetryAndSuccessfulSizeIsCachedPerModel() async {
    let library = ModelLibrary(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    for kind in [ModelKind.deepSeekV4, .deepSeekV41, .deepSeekV41_1017,
                 .deepSeekV41_1214, .deepSeekV41_1214Uncensored] {
      XCTAssertFalse(library.canRetryDSparkSize(for: kind))
      await library.refreshDSparkSize(for: kind) { _ in throw URLError(.timedOut) }
      XCTAssertTrue(library.canRetryDSparkSize(for: kind))
      XCTAssertNil(library.plannedDSparkBytes(for: kind))
      await library.refreshDSparkSize(for: kind) { requested in
        XCTAssertEqual(requested, kind)
        XCTAssertFalse(library.canRetryDSparkSize(for: kind))
        await library.refreshDSparkSize(for: kind) { _ in
          XCTFail("Concurrent request"); return 0
        }
        return 123
      }
      XCTAssertFalse(library.canRetryDSparkSize(for: kind))
      await library.refreshDSparkSize(for: kind) { _ in XCTFail("Already cached"); return 0 }
      XCTAssertEqual(library.plannedDSparkBytes(for: kind), 123)
    }
  }
}
