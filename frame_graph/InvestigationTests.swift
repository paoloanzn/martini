import Foundation

/// Offline only: exercise the same reader and analyses used by the viewer.
@main
struct InvestigationTests {
    static func main() throws {
        let location = URL(fileURLWithPath: "/graph.jsonl")
        func read(_ lines: String) throws -> Capture { try CaptureReader.decode(Data(lines.utf8), at: location) }
        func check(_ condition: @autoclosure () -> Bool, _ why: String) throws {
            if !condition() { throw CaptureError("Failed: " + why) }
        }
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
        try check(index.frames == [4, 5] && index.byCost.first == 4 && index.peakBusyNS == 50, "frame cost order")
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
        print("Frame investigation checks passed.")
    }
}
