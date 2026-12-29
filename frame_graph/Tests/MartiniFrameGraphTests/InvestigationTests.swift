import Foundation
import SwiftUI
import Testing
@testable import MartiniFrameGraph

/// Offline only: exercise the same reader and analyses used by the viewer.
struct InvestigationTests {
    @Test func displayedMeasurements() {
        #expect(timing(85) == "85 ns")
        #expect(timing(420_000) == "420 µs")
        #expect(timing(16_670_000) == 16.67.formatted() + " ms")
        #expect(timing(1_232_489_667) == 1.232.formatted() + " s")
        #expect(timing(-2_000_000) == (-2).formatted() + " ms")
        #expect(TimeScale(2_000_000_000).text(0) == "0 s")
        #expect(Comparison.change(from: 999_000, to: 1_000_000) == "\(0.999.formatted()) ms → 1 ms (+\(0.001.formatted()) ms)")
        #expect(Comparison.change(from: 2_000, to: 1_000) == "2 µs → 1 µs (\((-1).formatted()) µs)")
        #expect(!Comparison.change(from: 1_000_000_000, to: 1_000_000_001).contains("+0 s"))
        #expect(storageSize(0) == "0 B")
        #expect(storageSize(1024) == "1 KiB")
        #expect(storageSize(1 << 20) == "1 MiB")
        #expect(storageSize(1 << 30) == "1 GiB")
        let event = TraceSpan(track: .detail, title: "heap", frame: 1, start: 5_000, end: 8_000, amount: 0)
        let selection = TimelineSelection(span: event, origin: 6_000)
        #expect(selection.startText == (-1).formatted() + " µs")
        #expect(selection.endText == "2 µs")
        #expect(event.measurement == nil)
        let sample = TraceSpan(track: .memory, title: "metal_bytes", frame: 1, start: 1, end: 1, amount: 2048)
        #expect(sample.readout == "Metal memory · 2 KiB")
        let misses = TraceSpan(track: .memory, title: "cache_misses", frame: 1, start: 1, end: 1, amount: 0)
        #expect(misses.measurement == "0 slots")
        let scan = TraceSpan(track: .detail, title: "descriptor_scan", frame: 1, start: 5, end: 9, cpu: 0, amount: 8)
        #expect(scan.measuredCPU == nil && scan.measurement == "8 slots")
    }

    @Test @MainActor func frameDurationAndTrackSelection() throws {
        let capture = try CaptureReader.decode(Data(#"""
        {"event":"interval","frame":1,"stage":"startup","duration_ns":200,"ts_ns":200}
        {"event":"interval","frame":1,"stage":"encoding","duration_ns":10,"ts_ns":20,"command":1}
        {"event":"command_complete","frame":1,"command":1,"ok":1,"gpu_start_ns":20,"gpu_end_ns":25}
        {"event":"command_complete","frame":1,"command":2,"ok":1,"gpu_start_ns":55,"gpu_end_ns":60}
        {"event":"command_complete","frame":2,"command":3,"ok":1,"gpu_start_ns":25,"gpu_end_ns":55}
        {"event":"pass","frame":3,"pass":1,"type":"render","status":"completed"}
        """#.utf8), at: URL(fileURLWithPath: "/frames.jsonl"))
        let index = SearchIndex(capture)
        #expect(index.byDuration == [1, 2, 3])
        #expect(index.peakDurationNS == 50)
        #expect(capture.frames[1]?.busyNS == 10)
        #expect(capture.frameRanges[3] == nil)

        let study = Investigation()
        study.capture = capture
        study.frame = 1
        study.selected = 0
        study.workspace = .costs
        study.inspector = true
        let single = ProfileWindow(capture, frame: 1, scope: .frame)
        let commands = single.spans.filter { $0.track == .gpu }
        #expect(commands.count == 2)
        for command in commands {
            study.focusedInterval = TimelineSelection(span: command, origin: single.begin)
            #expect(study.inspectedID == command.pass)
        }
        study.focusedInterval = TimelineSelection(span: single.spans[try #require(single.gaps.first)], origin: single.begin)
        #expect(study.inspectedID == nil)
        let multiple = ProfileWindow(capture, frame: 1, scope: .window(2))
        let neighbor = try #require(multiple.spans.first { $0.frame == 2 })
        study.focusedInterval = TimelineSelection(span: neighbor, origin: multiple.begin)
        #expect(study.inspectedID == neighbor.pass)
        #expect(study.frame == 1 && study.selected == 0)
        study.workspace = .map
        #expect(study.focusedInterval == nil && study.inspectedID == 0)
    }

    @Test @MainActor func investigateCaptures() throws {
        let location = URL(fileURLWithPath: "/graph.jsonl")
        func read(_ lines: String) throws -> Capture { try CaptureReader.decode(Data(lines.utf8), at: location) }
        func check(_ condition: @autoclosure () -> Bool, _ why: String) throws {
            if !condition() { throw CaptureError("Failed: " + why) }
        }
        let sampled = try read(#"""
        {"event":"interval","stage":"encoding","frame":4,"thread":7,"command":1,"duration_ns":10,"thread_cpu_ns":8,"ts_ns":20}
        {"event":"command_submit","command":1,"frame":4,"ts_ns":21,"queue":3}
        {"event":"command_complete","command":1,"frame":4,"ok":1,"gpu_start_ns":25,"gpu_end_ns":40}
        {"event":"interval","stage":"encoding","frame":4,"thread":7,"command":2,"duration_ns":30,"thread_cpu_ns":18,"ts_ns":55}
        {"event":"command_submit","command":2,"frame":4,"ts_ns":56,"queue":3}
        {"event":"command_complete","command":2,"frame":4,"ok":1,"gpu_start_ns":60,"gpu_end_ns":80}
        {"event":"command_complete","command":3,"frame":5,"ok":1,"gpu_start_ns":48,"gpu_end_ns":52}
        {"event":"command_complete","command":4,"frame":5,"ok":1,"gpu_start_ns":73,"gpu_end_ns":90}
        {"event":"profile","command":2,"frame":4,"thread":7,"stage":"heap","start_ns":30,"ts_ns":47,"stack":["guest","encode"]}
        {"event":"profile","command":2,"frame":4,"stage":"gpu_compute","start_ns":62,"ts_ns":75}
        {"event":"memory","ts_ns":68,"metal_bytes":1000}
        {"event":"overhead","records":2,"lost":1}
        """#)
        let isolated = ProfileWindow(sampled, frame: 4, scope: .frame)
        try check(isolated.anchors.map(\.frame) == [4] && isolated.spans.allSatisfy { $0.frame == 4 },
                  "single frame excludes neighboring commands and global samples")
        try check(isolated.gpu == 35 && isolated.overlap == 15 && isolated.encodingCPU == 26 &&
                  isolated.gaps.map { isolated.spans[$0].length } == [20], "metrics use only this frame’s work")
        try check(sampled.frameRanges[4]?.count == isolated.duration && isolated.duration == 70,
                  "sidebar duration matches the timeline, including gaps and concurrent work")
        let overview = isolated.overview
        try check(overview.lanes.count < isolated.lanes.count && overview.gpu == isolated.gpu &&
                  overview.gaps.allSatisfy(overview.containsTrack) && overview.lanes.allSatisfy { [.cpu, .gpu, .gap].contains($0.track) },
                  "overview keeps CPU, GPU and gaps without changing timing")
        let stage = isolated.spans.firstIndex { $0.track == .stage }
        try check(stage.map { isolated.containsTrack(for: $0) && !overview.containsTrack(for: $0) } == true,
                  "detail intervals remain available by ID")
        let next = ProfileWindow(sampled, frame: 5, scope: .frame)
        try check(next.gpu == 21 && next.encoding == 0 && next.samples.isEmpty && next.chain.isEmpty,
                  "switching frames excludes overlapping encodes, stacks and dependencies")
        let wider = ProfileWindow(sampled, frame: 4, scope: .window(3))
        try check(wider.anchors.map(\.frame) == [4, 5] && wider.gpu == 49, "wider range stops at the last frame")
        let period = ProfileWindow(sampled, frame: 4, count: 1)
        try check(period.duration == 70 && period.encoding == 40 && period.gpu == 39 && period.overlap == 19,
                  "clipped CPU and GPU unions across frames and queues")
        try check(period.gaps.map { period.spans[$0].length } == [8, 8] &&
                  Set(period.gaps.map { period.spans[$0].title }) == ["Encoding in progress", "Submitted work pending"], "pending vs uncovered gaps")
        try check(period.samples == [["guest", "encode"]] && period.spans.contains { $0.track == .stage && $0.pass == 1 } &&
                  period.chain.count == 3 && period.spans.contains { $0.amount == 1000 }, "sample, interval and dependency correlation")
        try check(sampled.notes.contains { $0.contains("dropped") } && sampled.frames[4]?.stages["thread_cpu"] == 26, "incomplete profile and CPU accounting")
        let measured = try Comparison.compare(sampled, frame: 4, to: sampled, referenceFrame: 4)
        try check(measured.notes.contains { $0.contains("overlap: 15 ns") } && measured.notes.contains { $0.contains("gap: 20 ns") },
                  "comparison uses selected frame timing")
        try check(measured.overlappingWork.contains { $0.contains("overlap: 19 ns") } && measured.overlappingWork.contains { $0.contains("gap: 8 ns") },
                  "comparison separates neighboring commands")
        let html = try ReportExport.data(sampled, frame: 4, names: [:], comparison: measured, html: true)
        let report = String(decoding: html, as: UTF8.self)
        #expect(report.contains(#""Frame duration (ns)":70"#))
        #expect(report.contains(#""Encoding and GPU overlap (ns)":15"#))
        #expect(report.contains(#""Encoding and GPU overlap (ns)":19"#))
        #expect(report.contains(#""frameStartNS":10"#))
        let json = try ReportExport.data(sampled, frame: 4, names: [:], comparison: nil, html: false)
        let line = try #require(json.split(separator: 10).first)
        let summary = try #require(JSONSerialization.jsonObject(with: line) as? [String: Any])
        let metrics = try #require(summary["timeline"] as? [String: Int])
        #expect(metrics["Window (ns)"] == 70 && metrics["Overlap (ns)"] == 19)
        #expect(summary["frameStartNS"] == nil && summary["overlappingWork"] == nil)
        let first = period.move(nil, .right)
        try check(first != nil && period.move(first, .right) != first && period.move(first, .down) != first,
                  "keyboard navigation across time and between lanes")
        if ProcessInfo.processInfo.environment["MARTINI_RENDER_TESTS"] == "1" {
            for width in [340, 950] {
                let chart = TrackPlot(window: period, scale: 1, offset: 0, path: true, focus: .constant(first))
                    .frame(width: CGFloat(width), height: CGFloat(period.lanes.count + 1) * 32)
                    .environment(\.colorScheme, width == 340 ? .dark : .light)
                let render = ImageRenderer(content: chart)
                try check(render.cgImage?.width == width, "offscreen plot geometry")
            }
        }
        let referenced = try read(#"""
        {"event":"profile","frame":4,"stage":"heap","start_ns":1,"ts_ns":3,"stack_id":1,"stack":["guest","encode"]}
        {"event":"profile","frame":4,"stage":"heap","start_ns":5,"ts_ns":7,"stack_id":1}
        {"event":"command_submit","command":1,"frame":4,"ts_ns":9}
        """#)
        try check(referenced.spans.filter { $0.stack == ["guest", "encode"] }.count == 2, "resolve repeated stacks")
        let orphan = try? read(#"""
        {"event":"profile","frame":4,"stage":"heap","start_ns":1,"ts_ns":3,"stack_id":1}
        {"event":"command_submit","command":1,"frame":4,"ts_ns":9}
        """#)
        try check(orphan == nil, "stack references cannot cross files")
        let reversed = try? read(#"{"event":"profile","frame":4,"stage":"heap","start_ns":4,"ts_ns":2}"#)
        try check(reversed == nil, "reject negative profiler durations")
        // References are scoped to their owner. Only a successful composition is a frame image.
        let recorded = try read(#"""
        {"event":"pass","frame":4,"type":"render","status":"completed","pass":1,"preview":"image:1"}
        {"event":"image","pass":1,"id":1,"png":"iVBORw0KGgo="}
        {"event":"image","pass":1,"id":2,"png":"iVBORw0KGgo="}
        {"event":"access","pass":1,"resource":11,"access":"write","attachment":0,"after":"image:1"}
        {"event":"access","pass":1,"resource":12,"access":"write","attachment":1,"after":"image:2"}
        {"event":"pass","frame":4,"type":"present","status":"completed","pass":2,"frame_image":"image:3"}
        {"event":"image","pass":2,"id":3,"png":"iVBORw0KGgo="}
        {"event":"pass","frame":5,"type":"present","status":"failed","pass":3,"frame_image":"image:4"}
        {"event":"image","pass":3,"id":4,"png":"iVBORw0KGgo="}
        {"event":"pass","frame":6,"type":"present","status":"completed","pass":4,"frame_image":"image:3"}
        """#)
        let indexed = SearchIndex(recorded)
        let strip = try Filters().apply(to: recorded, index: indexed, names: [:], frame: 4, layer: .guest)
        try check(strip.pictures.map(\.role) == ["Color 0", "Color 1", "Composed frame"], "ordered distinct attachments and presentation")
        try check(recorded.frames[4]?.image?.fragment?.hasPrefix("image:3:2:") == true, "byte-range reference to owning presentation")
        try check(recorded.frames[5]?.image == nil && recorded.frames[6]?.image == nil && indexed.firstPicture.count == 1,
                  "failed presentation and foreign image reference are not frame images")
        try check(recorded.passes[3].findings.contains { $0.kind == "Missing frame image" }, "missing frame diagnostic")
        let fixture = try read(#"""
        {"event":"resource","id":1,"allocation":"heap","type":"texture"}
        {"event":"resource","id":2,"allocation":"heap","type":"texture"}
        {"event":"pass","frame":4,"command":1,"queue":"A","pass":1,"type":"render","status":"encoded"}
        {"event":"access","pass":1,"resource":1,"access":"write","mip":0,"slice":0,"store":"store"}
        {"event":"pass","frame":4,"queue":"A","pass":2,"type":"render","status":"refused"}
        {"event":"access","pass":2,"resource":2,"access":"write","mip":0,"slice":0}
        {"event":"pass","frame":5,"queue":"A","pass":3,"type":"render","status":"deferred"}
        {"event":"access","pass":3,"resource":1,"access":"write"}
        {"event":"pass","frame":5,"queue":"A","pass":4,"type":"compute","status":"completed"}
        {"event":"access","pass":4,"resource":2,"access":"read","mip":0,"slice":0}
        {"event":"access","pass":4,"resource":2,"access":"read","mip":1,"slice":0}
        {"event":"access","pass":4,"resource":1,"access":"binding"}
        {"event":"pass","frame":5,"queue":"B","pass":5,"type":"copy","status":"completed"}
        {"event":"access","pass":5,"resource":2,"access":"read","mip":0,"slice":0}
        {"event":"pass","frame":5,"queue":"C","pass":6,"type":"copy","status":"completed"}
        {"event":"pass","frame":5,"queue":"B","pass":7,"type":"copy","status":"completed"}
        {"event":"sync","from":4,"to":6,"evidence":"fence"}
        {"event":"sync","from":6,"to":7,"evidence":"event"}
        {"event":"access","pass":7,"resource":2,"access":"read","mip":0,"slice":0}
        {"event":"pass","frame":5,"queue":"B","pass":8,"type":"render","status":"completed"}
        {"event":"access","pass":8,"resource":1,"access":"read_write","load":"clear","store":"dontCare"}
        {"event":"pass","frame":5,"queue":"B","pass":9,"type":"present","status":"completed"}
        {"event":"access","pass":9,"resource":2,"access":"read"}
        {"event":"command_submit","frame":4,"command":1,"ts_ns":9}
        {"event":"command_complete","frame":4,"command":1,"gpu_start_ns":10,"gpu_end_ns":40,"ok":1}
        {"event":"submit","frame":4,"command":2,"draws":1}
        {"event":"complete","frame":4,"command":2,"gpu_start_ns":30,"gpu_end_ns":60,"ok":1}
        {"event":"gpu_profile","pass":4,"duration_ns":20,"source":"metal_replay"}
        {"event":"interval","frame":4,"stage":"encoding","duration_ns":200,"thread_cpu_ns":80}
        """#)
        try check(fixture.frames[4]?.busyNS == 50, "overlap union")
        try check(fixture.frames[4]?.stages["thread_cpu"] == 80, "CPU versus wall time")
        try check(fixture.passes[0].status == "completed" && fixture.passes[0].gpuNS == nil, "no attributed buffer duration")
        try check(fixture.passes[3].source == "metal_replay" && fixture.passes[3].gpuNS == 20, "profile attribution")
        let data = fixture.links.filter { $0.kind == .data }
        try check(data.count == 2 && Set(data.map(\.to)) == [3, 6], "mip, binding and transitive wait visibility")
        try check(data.allSatisfy { $0.from == 0 && $0.version == 1 }, "refused and deferred preserve previous writer")
        try check(fixture.passes[3].findings.contains { $0.kind == "stale_input" }, "missed update")
        try check(fixture.passes[4].findings.contains { $0.kind == "missing_sync" }, "unordered read")
        try check(fixture.passes[8].findings.contains { $0.kind == "read_after_discard" }, "discarded attachment")
        let index = SearchIndex(fixture)
        try check(index.frames == [4, 5] && index.byDuration.first == 4 && index.peakDurationNS == 51, "duration includes queue time")
        let history = try Filters(allocation: "heap", ancestors: [0, 3, 5, 6], detail: .command)
            .apply(to: fixture, index: index, names: [0: "A < B & C"], frame: 5, layer: .guest)
        try check(history.nodes.map(\.id) == [0, 3, 5, 6] && history.nodes[0].highlighted, "cross-frame allocation history")
        try check(history.links.count == 4 && history.ranked.first == 3, "visible edges and profiled cost order")
        let svg = DependencyMap.svg(history, coloring: .severity)
        try check(XMLParser(data: Data(svg.utf8)).parse() && svg.contains("A &lt; B &amp; C"), "parseable escaped SVG")
        try check(svg.contains("Synchronization: fence") && svg.contains("Data flow:"), "separate SVG edge evidence")
        let scoped = try Filters(query: "COMPUTE heap", showSync: false)
            .apply(to: fixture, index: index, names: [:], frame: 5, layer: .guest)
        try check(scoped.visible == [3] && scoped.links.isEmpty, "multi-term search doesn't leave dangling links")
        let ranges = try read(#"""
        {"event":"pass","frame":1,"queue":1,"pass":1,"type":"copy","status":"completed"}
        {"event":"access","pass":1,"resource":1,"access":"write","offset":0,"length":64}
        {"event":"pass","frame":1,"queue":1,"pass":2,"type":"copy","status":"completed"}
        {"event":"access","pass":2,"resource":1,"access":"write","offset":24,"length":8}
        {"event":"pass","frame":1,"queue":1,"pass":3,"type":"compute","status":"completed"}
        {"event":"access","pass":3,"resource":1,"access":"read","offset":16,"length":32}
        {"event":"pass","frame":1,"queue":1,"pass":4,"type":"compute","status":"failed"}
        {"event":"access","pass":4,"resource":1,"access":"write"}
        {"event":"pass","frame":1,"queue":1,"pass":5,"type":"compute","status":"completed"}
        {"event":"access","pass":5,"resource":1,"access":"read","offset":0,"length":64}
        """#)
        try check(Set(ranges.links.map(\.from)) == [0, 1] && ranges.links.allSatisfy { $0.to == 2 }, "split and failed ranges")
        let receipts = try read(#"""
        {"event":"pass","frame":4,"pass":1,"command":9,"status":"completed","command_status":"completed","command_gpu_start_ns":100,"command_gpu_end_ns":300}
        {"event":"pass","frame":4,"pass":2,"command":9,"status":"refused","command_status":"completed","command_gpu_start_ns":100,"command_gpu_end_ns":300}
        {"event":"pass","layer":"metal","frame":4,"pass":1,"command":9,"type":"compute","status":"encoded"}
        {"event":"operation","pass":1,"trace_path":"commands/cb0/ce1/disp0","kind":"dispatch","cs":"first"}
        {"event":"operation","pass":1,"trace_path":"commands/cb0/ce1/disp1","kind":"dispatch","cs":"second"}
        """#)
        try check(receipts.passes.count == 4 && receipts.frames[4]?.busyNS == 200, "one shared guest receipt")
        try check(receipts.passes[1].status == "refused" && receipts.passes[2].status == "completed", "receipt preserves refusal and confirms Metal")
        try check(receipts.passes[3].related == [0, 1, 2] && receipts.passes[0].gpuNS == nil, "buffer cost remains separate")
        try check(receipts.passes[2].operations.count == 2 && receipts.passes[2].pipeline["cs"] == "first, second", "pipeline changes in one encoder")
        let attempted = try read(#"""
        {"event":"capture","capture":"test"}
        {"event":"resource","id":1,"allocation":"target"}
        {"event":"pass","frame":1,"queue":1,"pass":1,"type":"render","status":"completed"}
        {"event":"access","pass":1,"resource":1,"access":"write"}
        {"event":"pass","frame":1,"queue":1,"pass":2,"type":"render","status":"refused"}
        {"event":"access","pass":2,"resource":1,"access":"binding","requested_access":"write"}
        {"event":"pass","frame":1,"queue":1,"pass":3,"type":"copy","status":"completed"}
        {"event":"access","pass":3,"resource":1,"access":"read"}
        {"event":"pass","frame":1,"queue":1,"pass":4,"type":"render","status":"failed"}
        {"event":"access","pass":4,"resource":1,"access":"binding","requested_access":"write"}
        {"event":"pass","frame":1,"queue":1,"pass":5,"type":"copy","status":"completed"}
        {"event":"access","pass":5,"resource":1,"access":"read"}
        {"event":"pass","frame":1,"queue":1,"pass":6,"type":"render","status":"completed","command":3}
        {"event":"command_complete","frame":1,"command":3,"ok":0}
        {"event":"command_complete","frame":1,"command":4}
        """#)
        try check(attempted.links.map(\.to) == [2] && attempted.passes[2].findings.contains { $0.kind == "stale_input" }, "failed vs refused write intent")
        try check(attempted.passes[5].status == "unconfirmed" && attempted.passes[7].status == "unconfirmed", "contradictory or absent outcome")
        try check(attempted.notes.contains { $0.contains("no end record") }, "truncated sidecar")
        let reference = try read(#"""
        {"event":"pass","frame":1,"pass":1,"type":"render","status":"completed"}
        {"event":"pipeline","pass":1,"ps":"shader-a"}
        {"event":"pass","frame":1,"pass":2,"type":"render","status":"completed"}
        {"event":"pipeline","pass":2,"ps":"shader-b"}
        """#)
        let candidate = try read(#"""
        {"event":"pass","frame":3,"pass":1,"type":"render","status":"refused"}
        {"event":"pipeline","pass":1,"ps":"shader-b"}
        {"event":"pass","frame":3,"pass":2,"type":"render","status":"completed"}
        {"event":"pipeline","pass":2,"ps":"shader-a"}
        """#)
        let comparison = try Comparison.compare(candidate, frame: 3, to: reference, referenceFrame: 1)
        try check(comparison.differences.count == 1 && comparison.differences[0].referenceID == 1, "identity despite reorder")
        let edited = try read(#"""
        {"event":"pass","frame":3,"pass":9,"type":"render","stable_id":"resolve","status":"refused"}
        {"event":"access","pass":9,"resource":"output","access":"binding","requested_access":"write","slot":1}
        """#)
        let original = try read(#"""
        {"event":"pass","frame":1,"pass":2,"type":"render","stable_id":"resolve","status":"completed"}
        {"event":"access","pass":2,"resource":"scene","access":"write","slot":0}
        """#)
        let delta = try Comparison.compare(edited, frame: 3, to: original, referenceFrame: 1)
        try check(delta.differences.count == 1 && delta.differences[0].referenceID == 0 && delta.differences[0].changes.count == 2, "stable pass with changed binding and outcome")
        do {
            _ = try read("{\"event\":\"pass\",\"pass\":1}\n{\"event\":\"pass\",\"pass\":1}")
            throw CaptureError("Duplicate pass ID accepted")
        } catch let error as CaptureError {
            try check(error.message.contains("graph.jsonl:2"), "file and line diagnostics")
        }
    }
}
