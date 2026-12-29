import AppKit
import Observation
import os

@Observable @MainActor
final class RunSession {
    private(set) var running = false
    private(set) var stopping = false
    private(set) var status = "Ready"
    private(set) var failed = false
    private(set) var output = ""
    private(set) var started = Date()
    private(set) var result: URL?
    private(set) var viewer: URL?
    private(set) var executedScript = ""
    @ObservationIgnored private var current: Process?

    static func environment(for step: Step, inheriting base: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        // Finder starts GUI apps with a minimal PATH. Prefer Apple clang over Homebrew LLVM.
        var env = base.filter { !$0.key.hasPrefix("MARTINI_") && !$0.key.hasPrefix("MTL_") }
        let paths = ["/opt/homebrew/bin", "/usr/local/bin", env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin",
                     "/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin"]
        env["PATH"] = paths.joined(separator: ":")
        return env.merging(step.environment) { _, selected in selected }
    }

    func clear() { output = "" }

    private func append(_ text: String) {
        output.append(text)
        if output.utf8.count > 256_000 { output = String(output.suffix(160_000)) }
    }

    func run(_ plan: LaunchPlan) async {
        guard !running, !plan.steps.isEmpty, plan.issues.isEmpty else { return }
        running = true
        stopping = false
        failed = false
        started = Date()
        executedScript = plan.script
        clear()
        defer {
            current = nil
            running = false
            stopping = false
            let time = Date().timeIntervalSince(started).formatted(.number.precision(.fractionLength(2)))
            append("\n\(status) in \(time) s\n")
        }

        do {
            if let folder = plan.capture {
                try FileManager.default.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
                result = folder
                viewer = URL(fileURLWithPath: plan.directory).appendingPathComponent("frame_graph/.build/Martini Frame Graph.app")
            }
            for (index, step) in plan.steps.enumerated() {
                status = step.name
                append("\n[\(index + 1)/\(plan.steps.count)] \(step.name)\n\(step.command)\n\n")
                let pipe = Pipe()
                let process = Process()
                process.currentDirectoryURL = URL(fileURLWithPath: plan.directory)
                process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
                process.arguments = [step.program] + step.arguments
                process.environment = Self.environment(for: step)
                process.standardOutput = pipe
                process.standardError = pipe
                process.standardInput = FileHandle.nullDevice
                try process.run()
                current = process
                let code = await drain(pipe, process: process)
                current = nil
                if stopping { status = "Stopped"; return }
                if code != 0 {
                    let reason = process.terminationReason == .uncaughtSignal ? "signal" : "exit"
                    status = "\(step.name) failed (\(reason) \(code))"
                    failed = true
                    return
                }
            }
            status = "Succeeded"
        } catch {
            failed = true
            status = "Launch failed"
            append(error.localizedDescription + "\n")
        }
    }

    // Trace flags can emit thousands of writes per frame. Keep draining the pipe
    // independently of text layout and limit how often we update the console.
    private func drain(_ pipe: Pipe, process: Process) async -> Int32 {
        let pending = OSAllocatedUnfairLock(initialState: Data())
        func flush(final: Bool) {
            let bytes = pending.withLock { data -> Data in
                let end = final ? data.endIndex : data.lastIndex(of: 10).map { $0 + 1 } ?? data.startIndex
                let slice = data[..<end]
                data.removeSubrange(..<end)
                return slice
            }
            if !bytes.isEmpty { append(String(decoding: bytes, as: UTF8.self)) }
        }
        let updates = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(80))
                flush(final: false)
            }
        }
        let code = await Task.detached {
            let stream = pipe.fileHandleForReading
            while true {
                let bytes = stream.availableData
                if bytes.isEmpty { break }
                pending.withLock { data in
                    data.append(bytes)
                    if data.count > 256_000 { data.removeFirst(data.count - 160_000) }
                }
            }
            process.waitUntilExit()
            return process.terminationStatus
        }.value
        updates.cancel()
        flush(final: true)
        return code
    }

    func stop() {
        guard let current, running, !stopping else { return }
        stopping = true
        status = "Stopping…"
        // CMake, Python and their workers share the subprocess's group on macOS.
        // Never signal the launcher's own process group.
        let pid = current.processIdentifier
        guard pid > 1 else { return }
        let target = getpgid(pid) == pid && pid != getpgrp() ? -pid : pid
        kill(target, SIGINT)
        Task {
            for signal in [SIGTERM, SIGKILL] {
                try? await Task.sleep(for: .seconds(2))
                guard self.current === current else { return }
                kill(target, signal)
            }
        }
    }

    var hasCapture: Bool {
        guard let result else { return false }
        return ["graph.jsonl", "frames.jsonl"].contains {
            FileManager.default.fileExists(atPath: result.appendingPathComponent($0).path)
        }
    }

    func showInFrameGraph() async throws {
        guard let result, let viewer else { return }
        let config = NSWorkspace.OpenConfiguration()
        config.arguments = [result.path]
        config.createsNewApplicationInstance = true
        _ = try await NSWorkspace.shared.openApplication(at: viewer, configuration: config)
    }
}
