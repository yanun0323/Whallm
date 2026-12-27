import Foundation
import XCTest

@testable import DeepSeekV4SSDApp

final class ThroughputTests: XCTestCase {
  @MainActor
  func testGenerationLengthIncludes512AndPreservesDefault() {
    XCTAssertEqual(ThroughputSession.generationLengths, [128, 512, 1024, 4096])
    let session = ThroughputSession()
    XCTAssertFalse(session.compareCacheReuse)
    XCTAssertEqual(session.generationLength, 128)
    session.generationLength = 512
    XCTAssertEqual(session.generationLength, 512)
    #if WHALLM_LOCAL_BUILD
    session.model = ThroughputSession.dryRunModel
    session.contextLengths = [1024]
    session.runDryRun()
    XCTAssertEqual(session.results.first?.generationLimit, 512)
    XCTAssertEqual(session.results.first?.generationTokens, 512)
    XCTAssertNil(session.error)
    #endif
  }

  @MainActor
  func testCompletionUnloadsOnceAfterAllTrialsAndKeepsResults() async throws {
    let session = ThroughputSession()
    session.model = "test-model"
    session.contextLengths = [1024, 4096]
    var events: [String] = []
    let finished = expectation(description: "unloaded")
    session.start(prepare: {}, run: { length, _ in
      events.append("run \(length)")
      return try Self.result(length)
    }, unload: {
      XCTAssertTrue(session.isRunning)
      XCTAssertTrue(session.isUnloading)
      events.append("unload")
      finished.fulfill()
    })
    await fulfillment(of: [finished], timeout: 2)
    await Self.waitForFinish(session)
    XCTAssertEqual(events, ["run 1024", "run 4096", "unload"])
    XCTAssertEqual(session.results.map(\.contextTokens), [1024, 4096])
    XCTAssertEqual(session.phase, "Benchmark complete")
  }

  @MainActor
  func testCacheComparisonRunsAdjacentPairsBeforeUnloadingAndExportsCounters() async throws {
    let session = ThroughputSession()
    session.model = "test-model"
    session.contextLengths = [4096, 1024]
    session.compareCacheReuse = true
    var calls: [Int] = []
    let finished = expectation(description: "unloaded after both pairs")
    session.start(prepare: {}, run: { length, _ in
      calls.append(length)
      var result = try Self.result(length)
      result.diagnostics = ThroughputDiagnostics(
        schemaVersion: 1, runtimeConfigJson: "{}", configSha256: "config",
        sourceFilesSha256: "source", throughFirstToken: nil, afterFirstToken: nil,
        requestTotal: ["hits": Double(calls.count), "misses": 2,
                       "bytes_read": 1_073_741_824, "wait_seconds": 0.25],
        initialResidentExperts: calls.count - 1, finalResidentExperts: calls.count,
        processDiskBytesRead: nil, decodeCacheEvalSeconds: nil, notes: "synthetic")
      return result
    }, unload: {
      XCTAssertEqual(calls, [1024, 1024, 4096, 4096])
      finished.fulfill()
    })
    await fulfillment(of: [finished], timeout: 2)
    await Self.waitForFinish(session)
    XCTAssertEqual(session.results.map(\.trial), [.first, .repeatRun, .first, .repeatRun])
    XCTAssertEqual(Set(session.results.map(\.id)).count, 4)
    XCTAssertEqual(session.results.map { ThroughputDiagnostics.value($0.diagnostics?.requestTotal, for: "hits") }, [1, 2, 3, 4])
    let text = try ThroughputOutputFormat.plainText.render(session.results)
    XCTAssertTrue(text.contains("Cache hits / misses"))
    XCTAssertTrue(text.contains("Residents (start / end)"))
    XCTAssertTrue(text.contains("0 / 1"))
    XCTAssertTrue(text.contains("First"))
    XCTAssertTrue(text.contains("Repeat"))
    XCTAssertTrue(try ThroughputOutputFormat.markdown.render(session.results).contains("| Repeat |"))
    let json = try ThroughputOutputFormat.json.render(session.results)
    XCTAssertTrue(json.contains("\"trial\" : \"repeat\""))
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let restored = try decoder.decode([ThroughputResult].self, from: Data(json.utf8))
    XCTAssertEqual(restored.map(\.trial), session.results.map(\.trial))
  }

  @MainActor
  func testCancellationUnloadsWithoutCancellingCleanupOrStartingAnotherRun() async throws {
    let session = ThroughputSession()
    session.model = "test-model"
    session.contextLengths = [1024, 4096]
    let entered = expectation(description: "second trial")
    let unloaded = expectation(description: "unloaded")
    var cleanupCount = 0
    session.start(prepare: {}, run: { length, _ in
      if length == 4096 {
        entered.fulfill()
        try await Task.sleep(for: .seconds(60))
      }
      return try Self.result(length)
    }, unload: {
      cleanupCount += 1
      XCTAssertFalse(Task.isCancelled)
      XCTAssertTrue(session.isRunning)
      session.cancel()
      session.start(prepare: { XCTFail("Must wait for unload") },
                    run: { length, _ in try Self.result(length) }, unload: {})
      try await Task.sleep(for: .milliseconds(10))
      XCTAssertFalse(Task.isCancelled)
      unloaded.fulfill()
    })
    await fulfillment(of: [entered], timeout: 2)
    session.cancel()
    await fulfillment(of: [unloaded], timeout: 2)
    await Self.waitForFinish(session)
    XCTAssertEqual(cleanupCount, 1)
    XCTAssertEqual(session.results.map(\.contextTokens), [1024])
    XCTAssertEqual(session.phase, "Benchmark cancelled")
    XCTAssertNil(session.error)
  }

  @MainActor
  func testTrialFailureUnloadsAndReportsCleanupFailure() async {
    let session = ThroughputSession()
    session.model = "test-model"
    session.contextLengths = [1024]
    let finished = expectation(description: "cleanup attempted")
    session.start(prepare: {}, run: { _, _ in throw TestFailure(message: "trial failed") }, unload: {
      finished.fulfill()
      throw TestFailure(message: "unload failed")
    })
    await fulfillment(of: [finished], timeout: 2)
    await Self.waitForFinish(session)
    XCTAssertTrue(session.error?.contains("trial failed") == true)
    XCTAssertTrue(session.error?.contains("unload failed") == true)
    XCTAssertEqual(session.phase, "Benchmark failed")
  }

  @MainActor
  func testPreparationFailureAndDryRunDoNotUnloadExistingModel() async {
    let session = ThroughputSession()
    session.model = "test-model"
    let entered = expectation(description: "prepare failed")
    session.start(prepare: {
      entered.fulfill()
      throw TestFailure(message: "server failed")
    }, run: { _, _ in XCTFail("Must not run"); return try Self.result(1024) },
       unload: { XCTFail("No benchmark model was requested") })
    await fulfillment(of: [entered], timeout: 2)
    await Self.waitForFinish(session)
    session.model = ThroughputSession.dryRunModel
    session.start(prepare: { XCTFail("Dry run must not start the server") },
                  run: { _, _ in XCTFail("Dry run must not request a model"); return try Self.result(1024) },
                  unload: { XCTFail("Dry run must not unload a model") })
    XCTAssertFalse(session.isRunning)
  }

  func testDiagnosticsDecodeWithOldServerCompatibilityAndExportRoundTrip() throws {
    var old = try Self.result(1024)
    XCTAssertNil(old.diagnostics)
    let json = #"{"schema_version":1,"runtime_config_json":"{\"qwen_prefill_read_experts\":4}","config_sha256":"config","source_files_sha256":"source","through_first_token":{"bytes_read":200,"wait_seconds":0.5},"after_first_token":{"prefill_seed_hits":2},"request_total":{"bytes_read":200},"initial_resident_experts":0,"final_resident_experts":8,"notes":"synthetic"}"#
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let evidence = try decoder.decode(ThroughputDiagnostics.self, from: Data(json.utf8))
    XCTAssertEqual(ThroughputDiagnostics.value(evidence.throughFirstToken, for: "bytes_read"), 200)
    XCTAssertEqual(ThroughputDiagnostics.value(evidence.afterFirstToken, for: "prefill_seed_hits"), 2)
    XCTAssertNil(evidence.processDiskBytesRead)
    old.diagnostics = evidence
    let exported = try ThroughputOutputFormat.json.render([old])
    let restored = try decoder.decode([ThroughputResult].self, from: Data(exported.utf8))
    XCTAssertEqual(restored.first?.diagnostics?.runtimeConfigJson, evidence.runtimeConfigJson)
    XCTAssertEqual(ThroughputDiagnostics.value(restored.first?.diagnostics?.throughFirstToken, for: "wait_seconds"), 0.5)
    XCTAssertEqual(restored.first?.generationTokens, old.generationTokens)
  }

  func testUnavailableExpertWaitRoundTripsAndDisplaysSeparatelyFromZero() throws {
    let unavailableJSON = #"{"schema_version":1,"runtime_config_json":"{}","config_sha256":"config","source_files_sha256":"source","through_first_token":{"wait_seconds":null},"after_first_token":{"wait_seconds":null},"request_total":{"bytes_read":1024,"wait_seconds":null},"notes":"synthetic"}"#
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let unavailable = try decoder.decode(ThroughputDiagnostics.self, from: Data(unavailableJSON.utf8))
    XCTAssertNil(ThroughputDiagnostics.value(unavailable.requestTotal, for: "wait_seconds"))
    var first = try Self.result(1024)
    first.trial = .first
    first.diagnostics = unavailable

    let zeroJSON = unavailableJSON.replacingOccurrences(of: "null", with: "0.0")
    let zero = try decoder.decode(ThroughputDiagnostics.self, from: Data(zeroJSON.utf8))
    var repeatRun = try Self.result(1024)
    repeatRun.trial = .repeatRun
    repeatRun.diagnostics = zero
    XCTAssertEqual(first.cells(compare: true).last, "—")
    XCTAssertEqual(repeatRun.cells(compare: true).last, "0.000")
    for format in [ThroughputOutputFormat.plainText, .markdown] {
      let rendered = try format.render([first, repeatRun])
      XCTAssertTrue(rendered.contains("—"))
      XCTAssertTrue(rendered.contains("0.000"))
    }
    let exported = try ThroughputOutputFormat.json.render([first, repeatRun])
    let objects = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(exported.utf8)) as? [[String: Any]])
    let firstDiagnostics = try XCTUnwrap(objects[0]["diagnostics"] as? [String: Any])
    for key in ["through_first_token", "after_first_token", "request_total"] {
      let counters = try XCTUnwrap(firstDiagnostics[key] as? [String: Any])
      XCTAssertTrue(counters["wait_seconds"] is NSNull)
    }
    let secondDiagnostics = try XCTUnwrap(objects[1]["diagnostics"] as? [String: Any])
    let counters = try XCTUnwrap(secondDiagnostics["request_total"] as? [String: Any])
    XCTAssertEqual(counters["wait_seconds"] as? Double, 0)
  }

  @MainActor
  func testConfigurationWaitWithNoPendingChangesAndCancellation() async throws {
    let server = ServerController()
    try await server.waitForModelConfigurationUpdates("test-model")
    let entered = expectation(description: "waiting task cancelled")
    let task = Task { @MainActor in
      while !Task.isCancelled { await Task.yield() }
      do {
        try await server.waitForModelConfigurationUpdates("test-model")
        XCTFail("Cancelled benchmark preparation must not continue")
      } catch { XCTAssertTrue(error is CancellationError) }
      entered.fulfill()
    }
    task.cancel()
    await fulfillment(of: [entered], timeout: 2)
  }

  private struct TestFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  @MainActor
  private static func waitForFinish(_ session: ThroughputSession) async {
    let deadline = ContinuousClock.now.advanced(by: .seconds(2))
    while session.isRunning && ContinuousClock.now < deadline { await Task.yield() }
    XCTAssertFalse(session.isRunning)
  }

  private static func result(_ length: Int) throws -> ThroughputResult {
    let data = "data: {\"result\":{\"model\":\"test-model\",\"context_tokens\":\(length),\"generation_tokens\":128,\"generation_limit\":128,\"ttft_ms\":500,\"tpot_ms\":10,\"prefill_tps\":100,\"decode_tps\":100,\"elapsed_seconds\":2,\"throughput_tps\":100,\"peak_app_memory_bytes\":1024,\"memory_scope\":\"app\",\"output_token_sha256\":\"test\",\"prompt_cache_reused_tokens\":0,\"benchmark_context\":\"code\",\"corpus_sha256\":\"test\"}}"
    return try XCTUnwrap(ThroughputEvent.decode(data)?.result)
  }

  @MainActor
  func testDryRunUsesSelectedOptionsWithoutStartingServer() throws {
    let session = ThroughputSession()
    let server = ServerController()
    let originalState = server.state
    session.model = ThroughputSession.dryRunModel
    session.contextLengths = [8192, 1024]
    session.generationLength = 4096
    session.benchmarkContext = .novel
    session.start(configuration: .localDefault, server: server, catalog: ModelCatalog(models: []))
    XCTAssertEqual(server.state, originalState)
    XCTAssertFalse(session.isRunning)
    XCTAssertNil(session.error)
    #if !WHALLM_LOCAL_BUILD
    XCTAssertFalse(ThroughputSession.dryRunAvailable)
    session.runDryRun()
    XCTAssertTrue(session.results.isEmpty)
    return
    #else
    XCTAssertTrue(ThroughputSession.dryRunAvailable)
    XCTAssertEqual(session.results.map(\.contextTokens), [1024, 8192])
    XCTAssertEqual(session.results.map(\.generationTokens), [4096, 4096])
    XCTAssertTrue(session.results.allSatisfy { $0.benchmarkContext == .novel && $0.model == "dry-run" && $0.slots == 2304 })
    XCTAssertTrue(session.results.allSatisfy { $0.temperature == 0 && $0.seed == 42 })
    let firstExport = try ThroughputOutputFormat.json.render(session.results)
    session.runDryRun()
    XCTAssertEqual(try ThroughputOutputFormat.json.render(session.results), firstExport)
    for format in ThroughputOutputFormat.allCases {
      XCTAssertTrue(try format.render(session.results).contains("dry-run"))
    }
    session.contextLengths = []
    session.runDryRun()
    XCTAssertNotNil(session.error)
    XCTAssertEqual(server.state, originalState)
    #endif
  }

  func testDurationFormattingCarriesAtUnitBoundaries() {
    let cases: [(Double, String)] = [
      (0, "0ms"), (0.1, "<1ms"), (0.999, "<1ms"), (1, "1ms"),
      (12.6, "13ms"), (99, "99ms"), (99.49, "99ms"), (99.5, "0.1s"),
      (100, "0.1s"), (500, "0.5s"), (1_000, "1s"), (1_234, "1.2s"),
      (59_000, "59s"), (59_949, "59.9s"), (59_950, "1m"),
      (60_000, "1m"), (61_000, "1m1s"), (61_500, "1m2s"),
      (3_599_000, "59m59s"), (3_599_500, "1h"), (3_600_000, "1h"),
      (3_660_000, "1h1m"), (3_690_000, "1h2m"), (86_340_000, "23h59m"),
      (86_370_000, "1d"), (86_400_000, "1d"), (90_000_000, "1d1h"),
      (123_456_789, "1d10h"), (172_800_000, "2d"),
    ]
    for (milliseconds, expected) in cases {
      XCTAssertEqual(ThroughputResult.duration(milliseconds: milliseconds), expected, "\(milliseconds)ms")
    }
    for milliseconds: Double? in [nil, -1, .nan, .infinity, -.infinity, .greatestFiniteMagnitude] {
      XCTAssertEqual(ThroughputResult.duration(milliseconds: milliseconds), "—")
    }
  }

  func testTimingCellsAndReadableExportsShareUnitsWithoutChangingJSON() throws {
    let event = try XCTUnwrap(ThroughputEvent.decode(#"data: {"result":{"model":"test-model","context_tokens":1024,"generation_tokens":128,"generation_limit":128,"ttft_ms":123456789,"tpot_ms":99,"prefill_tps":100,"decode_tps":100,"elapsed_seconds":3660,"throughput_tps":100,"output_token_sha256":"test","prompt_cache_reused_tokens":0,"benchmark_context":"code","corpus_sha256":"test"}}"#))
    let result = try XCTUnwrap(event.result)
    XCTAssertEqual(ThroughputResult.columns,
      ["Input / Output", "TTFT", "TPOT", "PP tok/s", "TG tok/s", "Total", "Throughput", "Peak Memory"])
    XCTAssertEqual(result.cells, ["1024 / 128", "1d10h", "99ms", "100.0", "100.0", "1h1m", "100.0", "—"])
    for format in [ThroughputOutputFormat.plainText, .markdown] {
      let text = try format.render([result])
      for value in ["1d10h", "99ms", "1h1m"] { XCTAssertTrue(text.contains(value)) }
      for old in ["TTFT (ms)", "TPOT (ms)", "Total (s)", "123456789"] {
        XCTAssertFalse(text.contains(old))
      }
    }
    let json = try ThroughputOutputFormat.json.render([result])
    let rows = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]])
    XCTAssertEqual(rows[0]["ttft_ms"] as? Double, 123_456_789)
    XCTAssertEqual(rows[0]["tpot_ms"] as? Double, 99)
    XCTAssertEqual(rows[0]["elapsed_seconds"] as? Double, 3_660)
  }

  func testBenchmarkLabelsLoadInAllThreeLanguages() {
    for (language, total, wait) in [
      (AppLanguage.english, "Total", "Expert wait"),
      (.traditionalChinese, "總時間", "專家等待時間"),
      (.simplifiedChinese, "总时间", "专家等待时间"),
    ] {
      XCTAssertEqual(L10n.string("Total", language: language), total)
      XCTAssertEqual(L10n.string("Expert wait", language: language), wait)
      XCTAssertEqual(L10n.string("TTFT", language: language), language == .english ? "TTFT" : "首 token")
      XCTAssertEqual(L10n.string("TPOT", language: language), language == .english ? "TPOT" : "每 token")
    }
    XCTAssertEqual(L10n.string("Peak Memory", language: .english), "Peak Memory")
    XCTAssertEqual(L10n.string("Peak Memory", language: .traditionalChinese), "記憶體峰值")
    XCTAssertEqual(L10n.string("Peak Memory", language: .simplifiedChinese), "内存峰值")
    XCTAssertEqual(L10n.string("Run Benchmark", language: .english), "Run Benchmark")
    XCTAssertEqual(L10n.string("Run Benchmark", language: .traditionalChinese), "執行測試")
    XCTAssertEqual(L10n.string("Run Benchmark", language: .simplifiedChinese), "运行测试")
    XCTAssertEqual(L10n.string("Compare cache reuse", language: .traditionalChinese), "比較快取重用")
    XCTAssertEqual(L10n.string("Compare cache reuse", language: .simplifiedChinese), "比较缓存复用")
    let samplingHint = "Throughput uses temperature 0 and seed 42. Other model settings still apply. Fixed sampling does not guarantee identical output across acceleration settings."
    for language in [AppLanguage.traditionalChinese, .simplifiedChinese] {
      XCTAssertNotEqual(L10n.string(samplingHint, language: language), samplingHint)
    }
  }

  func testDecodesActualCountsAndOptionalTimePerToken() throws {
    let event = try XCTUnwrap(ThroughputEvent.decode(#"data: {"result":{"model":"test-model","benchmark_context":"novel","corpus_sha256":"def","context_tokens":4096,"generation_tokens":1,"generation_limit":128,"ttft_ms":500,"tpot_ms":null,"prefill_tps":8192,"decode_tps":0,"elapsed_seconds":0.6,"throughput_tps":6828.3,"peak_app_memory_bytes":1073741824,"memory_scope":"app","output_token_sha256":"abc","prompt_cache_reused_tokens":0}}"#))
    let result = try XCTUnwrap(event.result)
    XCTAssertEqual(result.contextTokens, 4096)
    XCTAssertEqual(result.generationTokens, 1)
    XCTAssertEqual(result.generationLimit, 128)
    XCTAssertNil(result.tpotMs)
    XCTAssertEqual(result.cells[1], "0.5s")
    XCTAssertEqual(result.cells[2], "—")
    XCTAssertEqual(result.cells[5], "0.6s")
    XCTAssertEqual(result.peakAppMemoryBytes, 1073741824)
    XCTAssertEqual(result.memoryScope, "app")
    XCTAssertEqual(result.cells.last, "1.00 GiB")
    XCTAssertEqual(result.outputTokenSha256, "abc")
    XCTAssertEqual(result.benchmarkContext, .novel)
    XCTAssertEqual(result.corpusSha256, "def")
    XCTAssertNil(result.slots) // Older servers must not invent a current settings value.
    XCTAssertNil(result.temperature)
    XCTAssertNil(result.seed)
    let legacyExport = try ThroughputOutputFormat.json.render([result])
    XCTAssertFalse(legacyExport.contains("\"temperature\""))
    XCTAssertFalse(legacyExport.contains("\"seed\""))
  }

  func testResultExportsPreserveRunSettingsAndNumbers() throws {
    let event = try XCTUnwrap(ThroughputEvent.decode(#"data: {"result":{"model":"qwen-test","slots":2304,"temperature":0,"seed":42,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1,"benchmark_context":"code","corpus_sha256":"def","context_tokens":4096,"generation_tokens":128,"generation_limit":128,"ttft_ms":500,"tpot_ms":125,"prefill_tps":8192,"decode_tps":8,"elapsed_seconds":16.5,"throughput_tps":256,"peak_app_memory_bytes":1073741824,"memory_scope":"app","output_token_sha256":"abc","prompt_cache_reused_tokens":0,"finish_reason":"length"}}"#))
    let result = try XCTUnwrap(event.result)
    let json = try ThroughputOutputFormat.json.render([result])
    let rows = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]])
    XCTAssertEqual(rows[0]["peak_app_memory_bytes"] as? Double, 1073741824)
    XCTAssertEqual(rows[0]["memory_scope"] as? String, "app")
    XCTAssertNil(rows[0]["peak_memory_bytes"])
    XCTAssertEqual(rows[0]["slots"] as? Int, 2304)
    XCTAssertEqual(rows[0]["temperature"] as? Double, 0)
    XCTAssertEqual(rows[0]["seed"] as? Int, 42)
    XCTAssertEqual(rows[0]["top_p"] as? Double, 0.8)
    XCTAssertEqual(rows[0]["top_k"] as? Int, 20)
    XCTAssertEqual(rows[0]["min_p"] as? Double, 0)
    XCTAssertEqual(rows[0]["presence_penalty"] as? Double, 1.5)
    XCTAssertEqual(rows[0]["repetition_penalty"] as? Double, 1)
    XCTAssertEqual(rows[0]["context_tokens"] as? Int, 4096)
    XCTAssertEqual(rows[0]["benchmark_context"] as? String, "code")
    XCTAssertEqual(rows[0]["finish_reason"] as? String, "length")
    XCTAssertEqual(rows[0]["corpus_sha256"] as? String, "def")
    let plain = try ThroughputOutputFormat.plainText.render([result])
    XCTAssertTrue(plain.contains("Peak Memory"))
    XCTAssertTrue(plain.contains("Temperature"))
    XCTAssertTrue(plain.contains("Seed"))
    XCTAssertTrue(plain.contains("42"))
    XCTAssertFalse(plain.contains("MLX"))
    XCTAssertTrue(plain.contains("qwen-test"))
    XCTAssertTrue(plain.contains("2304"))
    XCTAssertTrue(plain.contains("4096 / 128"))
    XCTAssertTrue(plain.contains("0.5s"))
    XCTAssertTrue(plain.contains("0.1s"))
    XCTAssertTrue(plain.contains("16.5s"))
    XCTAssertFalse(plain.contains("\t"))
    XCTAssertEqual(plain.split(separator: "\n").count, 2)
    let markdown = try ThroughputOutputFormat.markdown.render([result])
    XCTAssertTrue(markdown.contains("| Peak Memory |"))
    XCTAssertTrue(markdown.hasPrefix("| Model | Context | Slots | Output limit |"))
    XCTAssertTrue(markdown.contains("| qwen-test | Code | 2304 | 128 | 4096 / 128 |"))
    XCTAssertEqual(markdown.split(separator: "\n").count, 3)
    let empty = try ThroughputOutputFormat.json.render([])
    XCTAssertEqual(try XCTUnwrap(JSONSerialization.jsonObject(with: Data(empty.utf8)) as? [Any]).count, 0)
  }

  func testUnavailableMemoryAndLegacyMLXAreNotReportedAsAppMemory() throws {
    for memory in ["\"peak_app_memory_bytes\":null", "\"peak_memory_bytes\":1073741824"] {
      let line = "data: {\"result\":{\"model\":\"test\",\"benchmark_context\":\"code\",\"corpus_sha256\":\"test\",\"context_tokens\":1024,\"generation_tokens\":1,\"generation_limit\":128,\"ttft_ms\":1,\"prefill_tps\":1,\"decode_tps\":1,\"elapsed_seconds\":1,\"throughput_tps\":1,\(memory),\"output_token_sha256\":\"test\",\"prompt_cache_reused_tokens\":0}}"
      let result = try XCTUnwrap(ThroughputEvent.decode(line)?.result)
      XCTAssertNil(result.peakAppMemoryBytes)
      XCTAssertEqual(result.cells.last, "—")
      let json = try ThroughputOutputFormat.json.render([result])
      XCTAssertFalse(json.contains("peak_memory_bytes"))
    }
  }

  func testDecodesProgressErrorsAndStreamFraming() throws {
    let progress = try XCTUnwrap(ThroughputEvent.decode(#"data: {"phase":"running","generated":32}"#))
    XCTAssertEqual(progress.phase, "running")
    XCTAssertEqual(progress.generated, 32)
    let error = try XCTUnwrap(ThroughputEvent.decode(#"data: {"error":{"message":"Model load failed"}}"#))
    XCTAssertEqual(error.error?.message, "Model load failed")
    XCTAssertNil(try ThroughputEvent.decode(": heartbeat"))
    XCTAssertNil(try ThroughputEvent.decode("data: [DONE]"))
    XCTAssertThrowsError(try ThroughputEvent.decode("data: invalid"))
  }
}
