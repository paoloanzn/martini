import AppKit
import ImageIO
import SwiftUI

struct IntervalDetails: View {
    let selection: TimelineSelection
    private var interval: TraceSpan { selection.span }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(interval.name).font(.headline)
            if interval.frame > 0 && interval.track != .gap {
                LabeledContent("Frame", value: String(interval.frame))
            }
            if let command = interval.command { LabeledContent("Command", value: String(command)) }
            if interval.thread > 0 && [.cpu, .detail, .guest].contains(interval.track) {
                LabeledContent("Thread", value: String(interval.thread))
            }
            if let visible = selection.visibleLength, visible < interval.length {
                LabeledContent("In window", value: timing(visible))
                LabeledContent("Full duration", value: timing(interval.length))
            } else if interval.length > 0 { LabeledContent("Duration", value: timing(interval.length)) }
            if let cpu = interval.measuredCPU { LabeledContent("CPU time", value: timing(cpu)) }
            if let measurement = interval.measurement {
                if interval.byteCount != nil { LabeledContent("Size", value: measurement) }
                else { Text(measurement) }
            }
            if let gap = selection.gap {
                coverage(gap)
            }
            LabeledContent(interval.length == 0 ? "Time" : "Start", value: selection.startText)
            if interval.length > 0 { LabeledContent("End", value: selection.endText) }
            Text("Relative to timeline start").font(.caption).foregroundStyle(.secondary)
            DisclosureGroup("Recorded values") {
                LabeledContent("Start", value: "\(interval.start) ns")
                if interval.length > 0 {
                    LabeledContent("End", value: "\(interval.end) ns")
                    LabeledContent("Duration", value: "\(interval.length) ns")
                    if let visible = selection.visibleLength, visible < interval.length {
                        LabeledContent("In window", value: "\(visible) ns")
                    }
                }
                if let gap = selection.gap {
                    ForEach(CommandGap.Activity.allCases, id: \.self) { activity in
                        LabeledContent(activity.rawValue, value: "\(gap.durations[activity] ?? 0) ns")
                    }
                }
                if let cpu = interval.measuredCPU { LabeledContent("CPU time", value: "\(cpu) ns") }
                if let bytes = interval.byteCount { LabeledContent("Size", value: "\(bytes) B") }
            }
            if !interval.stack.isEmpty {
                DisclosureGroup("Call Stack") {
                    Text(interval.stack.joined(separator: "\n")).font(.system(.caption, design: .monospaced))
                }
            }
        }.monospacedDigit().textSelection(.enabled)
    }

    @ViewBuilder private func coverage(_ gap: CommandGap) -> some View {
        Canvas { context, size in
            let scale = size.width / CGFloat(interval.length)
            for segment in gap.segments {
                let area = CGRect(x: CGFloat(segment.time.lowerBound - interval.start) * scale, y: 0,
                                  width: CGFloat(segment.time.count) * scale, height: size.height)
                context.fill(Path(area), with: .color(segment.activity.tint))
            }
        }
        .frame(height: 8).clipShape(Capsule()).accessibilityHidden(true)
        ForEach(CommandGap.Activity.allCases, id: \.self) { activity in
            let duration = gap.durations[activity] ?? 0
            LabeledContent {
                Text(timing(duration)).foregroundStyle(duration > 0 ? .primary : .tertiary)
            } label: {
                Label {
                    Text(activity.rawValue)
                } icon: {
                    Image(systemName: activity.symbol).foregroundStyle(activity.tint)
                }
            }
        }
        Text("Encoding counts only while no submitted command is pending.")
            .font(.caption).foregroundStyle(.secondary)
        Text(selection.frameOnly
             ? "This view excludes other frames. Choose With Overlap to see their commands during the gap."
             : "The capture shows no GPU commands in this gap. The device may still have been running other work.")
            .font(.callout).foregroundStyle(.secondary)
        Divider().padding(.vertical, 3)
    }
}

struct PassInspector: View {
    let capture: Capture
    let pass: Pass
    let links: [Link]
    let interval: TimelineSelection?
    let reference: Pass?
    let difference: Difference?
    @Binding var name: String
    @Binding var allocation: String?
    let select: (Int) -> Void
    let trace: (Int) -> Void

    private enum Page { case details, resources, links }
    @ViewState private var page = Page.details
    @ViewState private var inspection: InspectionPair?

    var body: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    Text(identity(pass)).lineLimit(1).minimumScaleFactor(0.85)
                    Spacer(minLength: 4)
                    Text(pass.status).fontWeight(.medium)
                }
                .font(.subheadline).foregroundStyle(.secondary)
                HStack(alignment: .firstTextBaseline) {
                    Text(pass.label).font(.title3.weight(.semibold)).lineLimit(2)
                        .textSelection(.enabled).help(pass.label)
                    Spacer(minLength: 0)
                    if let ns = pass.gpuNS {
                        Text(timing(ns)).monospacedDigit().help("\(pass.source ?? "GPU duration") · \(ns) ns")
                    }
                }
                HStack {
                    TextField("Custom name", text: $name)
                        .help("Name this pass without changing its recorded label")
                    if !name.isEmpty {
                        Button("Clear custom name", systemImage: "xmark.circle.fill") { name = "" }
                            .labelStyle(.iconOnly).buttonStyle(.borderless).help("Clear custom name")
                    }
                    Button("Trace Back", systemImage: "arrow.triangle.branch") { trace(pass.id) }
                        .disabled(!links.contains { $0.to == pass.id && $0.kind == .data })
                        .help("Follow recorded inputs back to their producers")
                }
                Picker("Inspector", selection: $page) {
                    Text("Details").tag(Page.details)
                    Text("Resources").tag(Page.resources)
                    Text("Links").tag(Page.links)
                }
                .pickerStyle(.segmented).labelsHidden()
            }
            .padding(14)
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    switch page {
                    case .details: details
                    case .resources: resources
                    case .links: connections
                    }
                }
                .padding(14)
            }
            .id(page).id(pass.id).id(interval?.span.start)
        }
        .controlSize(.small)
        .sheet(item: $inspection) { pair in
            ImageInspection(url: pair.url, comparison: pair.comparison, beforeAfter: pair.beforeAfter)
        }
    }

    private func identity(_ item: Pass) -> String {
        var parts = [item.layer.rawValue, item.kind]
        if let number = item.fields["pass"] { parts.append("#\(number)") }
        if item.frame >= 0 { parts.append("Frame \(item.frame)") }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder private var details: some View {
        if let interval { IntervalDetails(selection: interval) }
        if let url = pass.preview {
            preview(reference?.preview == nil ? "Preview" : "Compare with Reference",
                    url, against: reference?.preview)
        }
        ForEach(pass.findings.indices, id: \.self) { i in
            let finding = pass.findings[i]
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                switch finding.severity {
                case .error: Image(systemName: "xmark.octagon.fill").foregroundStyle(.red).accessibilityLabel("Error")
                case .warning: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange).accessibilityLabel("Warning")
                case .note: Image(systemName: "info.circle").foregroundStyle(.secondary).accessibilityLabel("Note")
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(finding.kind).fontWeight(.medium)
                    if finding.message != finding.kind { Text(finding.message).foregroundStyle(.secondary) }
                }
                .textSelection(.enabled)
            }
        }
        if difference != nil || reference != nil {
            heading("Reference")
            if let reference {
                Text(reference.label).textSelection(.enabled)
                metadata("Status", reference.status)
                if let ns = reference.gpuNS { metadata("GPU", timing(ns)) }
                if let source = reference.source { metadata("Source", source) }
                if pass.preview == nil, let url = reference.preview { preview("Reference", url) }
            } else {
                Text("No matching reference pass").foregroundStyle(.secondary)
            }
            if let difference {
                ForEach(difference.changes.indices, id: \.self) { i in
                    Label(difference.changes[i], systemImage: "plusminus").textSelection(.enabled)
                }
            }
        }
        heading("Execution")
        VStack(spacing: 6) {
            if let command = pass.command { metadata("Command", String(command)) }
            if let queue = pass.queue { metadata("Queue", queue) }
            if let path = pass.fields["trace_path"] { metadata("Trace path", path) }
            if let draws = pass.fields["draws"].flatMap(Int.init) { metadata("Draws", draws.formatted()) }
            if let dispatches = pass.fields["dispatches"].flatMap(Int.init) { metadata("Dispatches", dispatches.formatted()) }
            if let check = pass.dispatchCheck {
                metadata("Dispatch check", check.rawValue)
                    .help("The GPU predicted an empty grid before the first potentially active compute dispatch.")
            }
            if let grid = pass.indirectGrid {
                metadata("Metal grid", "\(grid.x) × \(grid.y) × \(grid.z)")
                    .help("Indirect threadgroup counts after validation and translation, in X, Y, Z order.")
                if grid.isEmpty {
                    metadata("Threadgroups", "0 launched")
                        .help("At least one grid dimension was zero. The measurement does not identify the cause.")
                }
            }
            if let path = pass.rayPath {
                metadata("Ray path", path)
                Text("The translated shader selects this path. Actual ray activity is unknown.")
                    .font(.caption).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
            }
            if let bytes = pass.fields["upload_bytes"].flatMap(Int.init) { metadata("Uploaded", storageSize(bytes)).help("\(bytes) B") }
            if let cpu = pass.fields["cpu_ns"].flatMap(Int.init), cpu >= 0 { metadata("CPU", timing(cpu)) }
            metadata("GPU", pass.gpuNS.map { timing($0) } ?? "Not recorded")
            if let source = pass.source { metadata("Source", source) }
            if let start = pass.gpuStart {
                if pass.layer == .runtime, let origin = interval?.origin ?? capture.frameRanges[pass.frame]?.lowerBound {
                    metadata(interval == nil ? "GPU start in frame" : "GPU start in timeline", timing(start - origin)).help("\(start) ns")
                } else {
                    // A replay's clock cannot be aligned to the live frame.
                    metadata("GPU source time", timing(start)).help("\(start) ns")
                }
            }
        }
        if !pass.pipeline.isEmpty {
            DisclosureGroup("Pipeline") { fields(pass.pipeline).padding(.top, 6) }
        }
        if !pass.operations.isEmpty {
            DisclosureGroup("Commands · \(pass.operations.count)") {
                ForEach(pass.operations.indices, id: \.self) { i in
                    let command = pass.operations[i]
                    let kind = command["kind"]?.capitalized ?? "Command"
                    DisclosureGroup {
                        fields(command).font(.system(.caption, design: .monospaced)).padding(.top, 8)
                    } label: {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("\(kind) \(i + 1)").fontWeight(.medium)
                            if let shader = command["cs"] ?? command["ps"] ?? command["vs"] {
                                Text(shader).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
        }
        records("Pass record", pass.fields)
        if let frame = capture.frames[pass.frame] { records("Frame record", frame.fields) }
        records("Capture record", capture.fields)
    }

    @ViewBuilder private var resources: some View {
        if pass.accesses.isEmpty {
            empty("No recorded resource accesses", icon: "square.stack.3d.up")
        } else {
            HStack {
                Text("Accesses · \(pass.accesses.count)").font(.headline)
                Spacer()
                if allocation != nil { Button("Clear Highlight") { allocation = nil } }
            }
            ForEach(pass.accesses.indices, id: \.self) { i in
                resource(pass.accesses[i])
                Divider()
            }
        }
    }

    private func resource(_ access: Access) -> some View {
        let active = allocation == access.allocation
        let fields = access.fields
        let format = fields["format"] ?? fields["type"]
        let slot = [fields["stage"], fields["slot"].map { "Slot \($0)" },
                    fields["attachment"].map { "Attachment \($0)" }].compactMap { $0 }
        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text(access.mode.replacingOccurrences(of: "_", with: " / ").capitalized).font(.headline)
                if let version = access.version { Text("v\(String(version))").foregroundStyle(.secondary) }
                Spacer()
                Button(active ? "Highlighted" : "Highlight", systemImage: active ? "eye.fill" : "eye") {
                    allocation = active ? nil : access.allocation
                }
                .buttonStyle(.borderless).foregroundStyle(active ? Color.accentColor : .secondary)
                .help("Highlight passes using this allocation")
            }
            if !slot.isEmpty { Text(slot.joined(separator: " · ")).foregroundStyle(.secondary) }
            metadata("Resource", access.resource)
            if access.allocation != access.resource { metadata("Allocation", access.allocation) }
            if let width = fields["width"], let height = fields["height"] {
                metadata("Size", "\(width) × \(height) px")
            }
            if let bytes = fields["row_pitch"].flatMap(Int.init) { metadata("Row pitch", storageSize(bytes)).help("\(bytes) B") }
            if let bytes = fields["length"].flatMap(Int.init) { metadata("Length", storageSize(bytes)).help("\(bytes) B") }
            if let offset = fields["offset"] { metadata("Offset", "\(offset) B") }
            if let format { metadata("Format", format) }
            if let load = fields["load"] { metadata("Load", load) }
            if let store = fields["store"] { metadata("Store", store) }
            if let resolution = access.resolution { Text(resolution).foregroundStyle(.secondary).textSelection(.enabled) }
            if let evidence = fields["evidence"] { metadata("Evidence", evidence) }
            if let after = access.after {
                preview(access.before == nil ? "Preview" : "Before / After", after,
                        against: access.before, beforeAfter: true)
            } else if let before = access.before { preview("Before", before) }
            records("Access record", fields)
        }
    }

    @ViewBuilder private var connections: some View {
        if links.isEmpty && pass.related.isEmpty {
            empty("No recorded connections", icon: "point.3.connected.trianglepath.dotted")
        }
        if !pass.related.isEmpty {
            heading("Related commands")
            ForEach(pass.related, id: \.self) { id in destination(id) }
        }
        dependencies("Producers", links.filter { $0.kind == .data && $0.to == pass.id })
        dependencies("Consumers", links.filter { $0.kind == .data && $0.from == pass.id })
        dependencies("Synchronization", links.filter { $0.kind == .sync })
    }

    @ViewBuilder private func dependencies(_ title: String, _ edges: [Link]) -> some View {
        if !edges.isEmpty {
            heading("\(title) · \(edges.count)")
            ForEach(edges.indices, id: \.self) { index in
                let edge = edges[index]
                let incoming = edge.to == pass.id
                VStack(alignment: .leading, spacing: 6) {
                    destination(incoming ? edge.from : edge.to)
                    if edge.kind == .sync {
                        Text(incoming ? "Incoming synchronization" : "Outgoing synchronization").fontWeight(.medium)
                    }
                    if let id = edge.resource { metadata("Resource", id) }
                    if let version = edge.version { metadata("Version", String(version)) }
                    Text(edge.evidence).foregroundStyle(.secondary).textSelection(.enabled)
                }
            }
        }
    }

    @ViewBuilder private func destination(_ id: Int) -> some View {
        if capture.passes.indices.contains(id) {
            let target = capture.passes[id]
            Button { select(id) } label: {
                HStack {
                    if let url = target.preview {
                        CaptureImage(url: url, maxPixels: 120).frame(width: 48, height: 36)
                            .clipShape(.rect(cornerRadius: 4))
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        Text(target.label).fontWeight(.medium).foregroundStyle(Color.accentColor).lineLimit(2)
                        Text(identity(target)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain).help("Inspect \(target.label)")
        }
    }

    private func preview(_ title: String, _ url: URL, against other: URL? = nil, beforeAfter: Bool = false) -> some View {
        Button {
            inspection = InspectionPair(url: url, comparison: other, beforeAfter: beforeAfter)
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                CaptureImage(url: url, maxPixels: 1100)
                    .frame(maxWidth: .infinity).frame(height: 148)
                    .background(.quaternary, in: .rect(cornerRadius: 8)).clipShape(.rect(cornerRadius: 8))
                HStack {
                    Text(title)
                    Spacer()
                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                }
                .font(.subheadline.weight(.medium)).foregroundStyle(Color.accentColor)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help("Inspect \(url.lastPathComponent) at full resolution")
    }

    private func heading(_ title: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Divider()
            Text(title).font(.headline).accessibilityAddTraits(.isHeader)
        }
    }

    private func empty(_ message: String, icon: String) -> some View {
        Label(message, systemImage: icon).foregroundStyle(.secondary).padding(.vertical)
    }

    private func metadata(_ key: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(key).foregroundStyle(.secondary).frame(maxWidth: 100, alignment: .leading)
            Text(value).monospacedDigit().multilineTextAlignment(.trailing)
                .frame(maxWidth: .infinity, alignment: .trailing)
        }
        .textSelection(.enabled)
        .contextMenu { Button("Copy Value") { copyInspectionText(value) } }
    }

    private func fields(_ values: Fields) -> some View {
        VStack(spacing: 6) {
            ForEach(values.keys.sorted(), id: \.self) { key in metadata(key, values[key] ?? "") }
        }
    }

    @ViewBuilder private func records(_ title: String, _ values: Fields) -> some View {
        if !values.isEmpty {
            DisclosureGroup(title) { fields(values).font(.system(.caption, design: .monospaced)).padding(.top, 6) }
        }
    }
}

@MainActor private func copyInspectionText(_ value: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(value, forType: .string)
}

// MARK: - Shared preview loading

enum PreviewDecoder {
    // Bound decoded storage before asking Image I/O to allocate a raster.
    private static let pixelLimit = 96 * 1024 * 1024

    private static func bytes(_ url: URL) -> Data? {
        guard let fragment = url.fragment else { return try? Data(contentsOf: url, options: .mappedIfSafe) }
        let fields = fragment.split(separator: ":")
        guard fields.count == 5, fields[0] == "image", let number = Int(fields[1]), let owner = Int(fields[2]),
              let offset = UInt64(fields[3]), let count = Int(fields[4]), count > 0, count <= 128 * 1024 * 1024,
              let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? file.close() }
        do {
            try file.seek(toOffset: offset)
            guard let bytes = try file.read(upToCount: count), bytes.count == count,
                  let row = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                  row["event"] as? String == "image", row["id"] as? Int == number, row["pass"] as? Int == owner,
                  let png = row["png"] as? String, let data = Data(base64Encoded: png),
                  data.starts(with: [137, 80, 78, 71, 13, 10, 26, 10]) else { return nil }
            return data
        } catch { return nil }
    }

    nonisolated static func image(_ url: URL, maxPixels: Int?) -> CGImage? {
        guard url.isFileURL, (maxPixels ?? 1) > 0, let data = bytes(url) else { return nil }
        if data.starts(with: [80, 54]) { return ppm(data, maxPixels: maxPixels) }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0, width <= pixelLimit / height else { return nil }
        var options: [CFString: Any] = [kCGImageSourceShouldCacheImmediately: true]
        if let maxPixels, max(width, height) > maxPixels {
            options[kCGImageSourceCreateThumbnailFromImageAlways] = true
            options[kCGImageSourceThumbnailMaxPixelSize] = maxPixels
            return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        }
        return CGImageSourceCreateImageAtIndex(source, 0, options as CFDictionary)
    }

    // Martini writes binary P6 with one byte per channel. Consume exactly the
    // raster delimiter: even a newline or '#' can be the first red sample.
    private static func ppm(_ data: Data, maxPixels: Int?) -> CGImage? {
        var cursor = 2
        func whitespace(_ c: UInt8) -> Bool { c == 32 || (9...13).contains(c) }
        func number() -> Int? {
            while cursor < data.count {
                if data[cursor] == 35 {
                    while cursor < data.count, data[cursor] != 10, data[cursor] != 13 { cursor += 1 }
                } else if whitespace(data[cursor]) { cursor += 1 } else { break }
            }
            let start = cursor
            while cursor < data.count, (48...57).contains(data[cursor]), cursor - start < 10 { cursor += 1 }
            return Int(String(decoding: data[start..<cursor], as: UTF8.self))
        }
        guard data.count > 2, whitespace(data[2]), let width = number(), let height = number(),
              width > 0, height > 0, width <= pixelLimit / height, number() == 255,
              cursor < data.count, whitespace(data[cursor]), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let count = width * height * 3
        cursor += 1
        if data[cursor - 1] == 13, data.count - cursor == count + 1, data[cursor] == 10 { cursor += 1 }
        guard data.count - cursor >= count,
              let provider = CGDataProvider(data: data[cursor..<(cursor + count)] as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
                                  bytesPerRow: width * 3, space: space, bitmapInfo: [], provider: provider,
                                  decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        guard let maxPixels, max(width, height) > maxPixels else { return image }
        let w = max(1, width * maxPixels / max(width, height))
        let h = max(1, height * maxPixels / max(width, height))
        guard let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.interpolationQuality = .medium
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return context.makeImage()
    }

    @concurrent static func load(_ url: URL, maxPixels: Int? = nil) async -> CGImage? {
        guard !Task.isCancelled else { return nil }
        return image(url, maxPixels: maxPixels)
    }
}

struct CaptureImage: View {
    let url: URL
    let maxPixels: Int
    @ViewState private var image: CGImage?
    @ViewState private var failed = false

    var body: some View {
        Group {
            if let image {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
            } else if failed {
                Image(systemName: "exclamationmark.triangle").foregroundStyle(.secondary)
                    .accessibilityLabel("Preview unavailable")
            } else {
                ProgressView().controlSize(.small)
            }
        }
        .task(id: Request(url: url, size: maxPixels)) {
            failed = false
            image = nil
            let decoded = await PreviewDecoder.load(url, maxPixels: maxPixels)
            guard !Task.isCancelled else { return }
            image = decoded
            failed = decoded == nil
        }
    }

    private struct Request: Equatable { let url: URL; let size: Int }
}

// MARK: - Image sheet

private struct InspectionPair: Identifiable, Hashable {
    var id: Self { self }
    let url: URL
    let comparison: URL?
    let beforeAfter: Bool
    var first: String { beforeAfter ? "Before" : "Reference" }
    var second: String { beforeAfter ? "After" : "Current" }
}

struct ImageInspection: View {
    let url: URL
    let comparison: URL?
    private let beforeAfter: Bool
    @Environment(\.dismiss) private var dismiss

    init(url: URL, comparison: URL?, beforeAfter: Bool = false) {
        self.url = url
        self.comparison = comparison
        self.beforeAfter = beforeAfter
    }

    var body: some View {
        let pair = InspectionPair(url: url, comparison: comparison, beforeAfter: beforeAfter)
        InspectionHost(pair: pair, close: { dismiss() })
            .id(pair)
            .frame(minWidth: 610, idealWidth: 980, maxWidth: .infinity,
                   minHeight: 400, idealHeight: 680, maxHeight: .infinity)
    }
}

// A sheet can't toggle its window full screen. Move only its hosting view,
// keeping the same pixel selection, split position and zoom across transitions.
private struct InspectionHost: NSViewRepresentable {
    let pair: InspectionPair
    let close: () -> Void

    @MainActor final class Coordinator {
        weak var host: NSView?

        func toggle() -> Bool {
            guard let host, let screen = host.window?.screen else { return false }
            if host.isInFullScreenMode {
                host.exitFullScreenMode(options: nil)
            } else {
                let options: NSApplication.PresentationOptions = [.autoHideDock, .autoHideMenuBar]
                _ = host.enterFullScreenMode(screen, withOptions: [
                    .fullScreenModeAllScreens: false,
                    .fullScreenModeApplicationPresentationOptions: options.rawValue
                ])
            }
            return host.isInFullScreenMode
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSView {
        let container = NSView()
        let desk = InspectionDesk(pair: pair, toggle: context.coordinator.toggle, close: close)
        let host = NSHostingView(rootView: desk)
        host.sizingOptions = []
        host.frame = container.bounds
        host.autoresizingMask = [.width, .height]
        context.coordinator.host = host
        container.addSubview(host)
        return container
    }

    func updateNSView(_ nsView: NSView, context: Context) {}

    static func dismantleNSView(_ nsView: NSView, coordinator: Coordinator) {
        if coordinator.host?.isInFullScreenMode == true { coordinator.host?.exitFullScreenMode(options: nil) }
    }
}

private struct InspectionDesk: View {
    let pair: InspectionPair
    let toggle: () -> Bool
    let close: () -> Void

    private enum Side { case first, split, second }
    @ViewState private var side = Side.second
    @ViewState private var current: CGImage?
    @ViewState private var comparison: CGImage?
    @ViewState private var loaded = false
    @ViewState private var fullScreen = false
    @ViewState private var split: CGFloat = 0.5
    @ViewState private var lens = ImageLens()
    @ViewState private var pointer: CGPoint?
    @ViewState private var pinned: CGPoint?
    @Environment(\.displayScale) private var displayScale

    private var equalSize: Bool {
        guard let current, let comparison else { return false }
        return current.width == comparison.width && current.height == comparison.height
    }

    private var chosen: CGImage? { side == .first ? comparison : current }
    private var file: URL { side == .first ? pair.comparison ?? pair.url : pair.url }
    private var pixel: CGPoint? { pinned ?? pointer.flatMap { lens.pixel(at: $0) } }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(file.lastPathComponent).font(.headline).lineLimit(1).truncationMode(.middle).help(file.path)
                    if let image = chosen {
                        Text("\(image.width.formatted(.number.grouping(.never))) × \(image.height.formatted(.number.grouping(.never))) px")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
                if current != nil, comparison != nil {
                    Picker("Image", selection: $side) {
                        Text(pair.first).tag(Side.first)
                        if equalSize { Text("Split").tag(Side.split) }
                        Text(pair.second).tag(Side.second)
                    }
                    .labelsHidden().pickerStyle(.segmented).fixedSize()
                }
                Button(fullScreen ? "Exit Full Screen" : "Enter Full Screen",
                       systemImage: fullScreen ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right") {
                    fullScreen = toggle()
                }
                .labelStyle(.iconOnly).keyboardShortcut("f", modifiers: [.control, .command])
                .help(fullScreen ? "Exit Full Screen" : "Enter Full Screen")
                Button("Done") {
                    if fullScreen { fullScreen = toggle() }
                    close()
                }
                .keyboardShortcut(.defaultAction)
            }
            .padding(14)
            if loaded, let image = chosen {
                if let other = pair.comparison, comparison == nil || current == nil {
                    Text("Cannot open \((comparison == nil ? other : pair.url).lastPathComponent)")
                        .foregroundStyle(.secondary).padding(.bottom, 8)
                } else if comparison != nil && !equalSize {
                    Text("Different image sizes · Split view unavailable").foregroundStyle(.secondary).padding(.bottom, 8)
                }
                surface(image)
                readout(image).frame(minHeight: 40)
            } else if loaded {
                ContentUnavailableView("Image unavailable", systemImage: "photo",
                                       description: Text("Cannot decode \(pair.url.lastPathComponent)."))
            } else {
                ProgressView("Opening image…").frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(.background)
        .onExitCommand {
            if fullScreen { fullScreen = toggle() } else { close() }
        }
        .task {
            guard !loaded else { return }
            let image = await PreviewDecoder.load(pair.url)
            var other: CGImage?
            if let url = pair.comparison { other = await PreviewDecoder.load(url) }
            guard !Task.isCancelled else { return }
            current = image
            comparison = other
            if image == nil, other != nil { side = .first }
            if let first = image ?? other { lens.configure(first) }
            loaded = true
        }
        .onChange(of: side) {
            if !equalSize, let chosen { lens.configure(chosen); pinned = nil }
        }
    }

    private func surface(_ image: CGImage) -> some View {
        ZStack(alignment: .bottom) {
            Canvas { context, size in
                let destination = lens.rect
                let quality: Image.Interpolation = lens.scale * displayScale >= 1 ? .none : .high
                let primary = Image(decorative: image, scale: 1).interpolation(quality)
                if side == .split, let comparison {
                    let x = size.width * split
                    var left = context
                    left.clip(to: Path(CGRect(x: 0, y: 0, width: x, height: size.height)))
                    left.draw(Image(decorative: comparison, scale: 1).interpolation(quality), in: destination)
                    var right = context
                    right.clip(to: Path(CGRect(x: x, y: 0, width: size.width - x, height: size.height)))
                    right.draw(primary, in: destination)
                    let divider = CGRect(x: x - 0.5, y: 0, width: 1, height: size.height)
                    context.fill(Path(divider.insetBy(dx: -1, dy: 0)), with: .color(.black.opacity(0.55)))
                    context.fill(Path(divider), with: .color(.white))
                } else {
                    context.draw(primary, in: destination)
                }
                if let pixel, pinned != nil || lens.scale >= 6 {
                    let length = max(lens.scale, 8)
                    let marker = CGRect(x: destination.minX + (pixel.x + 0.5) * lens.scale - length / 2,
                                        y: destination.minY + (pixel.y + 0.5) * lens.scale - length / 2,
                                        width: length, height: length)
                    context.stroke(Path(marker), with: .color(.black), lineWidth: 3)
                    context.stroke(Path(marker), with: .color(.white), lineWidth: 1)
                }
            }
            .accessibilityLabel("Image pixels")
            .onGeometryChange(for: CGSize.self) { $0.size } action: { lens.resize($0) }
            .overlay {
                ImagePointer(divider: side == .split ? split : nil, moveDivider: { split = $0 },
                             onHover: { pointer = $0 }, onClick: { location in
                    let point = lens.pixel(at: location)
                    pinned = point == pinned ? nil : point
                }, onPan: { delta in
                    lens.pan(delta)
                }, onZoom: { factor, point in
                    lens.zoom(to: lens.scale * factor, about: point)
                })
            }
            if side == .split {
                Image(systemName: "arrow.left.and.right")
                    .foregroundStyle(.white).padding(6).background(.black.opacity(0.7), in: Circle())
                    .position(x: lens.viewport.width * split, y: lens.viewport.height / 2)
                    .allowsHitTesting(false)
            }
            controls.padding(.bottom, 12)
        }
        .background(Color(white: 0.12)).clipped()
    }

    private var controls: some View {
        HStack(spacing: 10) {
            if side == .split {
                Text(pair.first)
                Slider(value: $split).frame(width: 94).accessibilityLabel("Split position")
                Text(pair.second)
                Divider().frame(height: 18)
            }
            Button("Zoom Out", systemImage: "minus.magnifyingglass") { lens.zoom(to: lens.scale / 1.5) }
                .keyboardShortcut("-").help("Zoom Out")
            Text(Double(lens.scale * displayScale).formatted(.percent.precision(.fractionLength(0))))
                .monospacedDigit().frame(minWidth: 52)
            Button("Zoom In", systemImage: "plus.magnifyingglass") { lens.zoom(to: lens.scale * 1.5) }
                .keyboardShortcut("+").help("Zoom In")
            Divider().frame(height: 18)
            Button("1:1") { lens.zoom(to: 1 / displayScale) }
                .keyboardShortcut("1").help("Actual pixels")
            Button("Fit") { lens.fit() }.keyboardShortcut("0").help("Fit to window")
        }
        .labelStyle(.iconOnly).buttonStyle(.borderless)
        .font(.subheadline).padding(.horizontal, 16).padding(.vertical, 8)
        .modifier(InspectionGlass())
    }

    @ViewBuilder private func readout(_ image: CGImage) -> some View {
        if let pixel {
            HStack(spacing: 10) {
                if pinned != nil {
                    Button("Unpin", systemImage: "pin.slash") { pinned = nil }
                        .labelStyle(.iconOnly).buttonStyle(.borderless).help("Unpin pixel")
                }
                Text("x \(String(Int(pixel.x)))  y \(String(Int(pixel.y)))")
                if equalSize, let comparison, let current {
                    sample(comparison, at: pixel, label: pair.first)
                    sample(current, at: pixel, label: pair.second)
                } else {
                    sample(image, at: pixel, label: "RGBA")
                }
            }
            .font(.system(.caption, design: .monospaced))
        } else {
            Text("Scroll or pinch to zoom  ·  Drag to pan  ·  Click to pin a pixel")
                .font(.callout).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private func sample(_ image: CGImage, at point: CGPoint, label: String) -> some View {
        if let color = PixelSample(image, point: point) {
            Button {
                copyInspectionText("\(label) (\(Int(point.x)), \(Int(point.y))) sRGB \(color.hex)")
            } label: {
                HStack(spacing: 5) {
                    Text(label).foregroundStyle(.secondary)
                    RoundedRectangle(cornerRadius: 3).fill(color.swatch).frame(width: 14, height: 14)
                        .overlay { RoundedRectangle(cornerRadius: 3).stroke(.secondary, lineWidth: 0.5) }
                    Text(color.hex)
                }
            }
            .buttonStyle(.plain).help("Copy pixel coordinates and sRGB #RRGGBBAA")
        }
    }
}

private struct InspectionGlass: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 26, *) { content.glassEffect(.regular, in: Capsule()) }
        else { content.background(.regularMaterial, in: Capsule()) }
    }
}

private struct PixelSample {
    let hex: String
    let swatch: Color

    // Sampling the cropped preview in an explicit color space handles grayscale,
    // indexed and wide-gamut PNGs as well as RGB, independently of screen scale.
    init?(_ image: CGImage, point: CGPoint) {
        guard let sample = image.cropping(to: CGRect(origin: point, size: CGSize(width: 1, height: 1))),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
                                      space: space, bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue |
                                        CGImageAlphaInfo.premultipliedLast.rawValue),
              let bytes = context.data?.assumingMemoryBound(to: UInt8.self) else { return nil }
        context.setBlendMode(.copy)
        context.draw(sample, in: CGRect(x: 0, y: 0, width: 1, height: 1))
        let rgba = withExtendedLifetime(context) { Array(UnsafeBufferPointer(start: bytes, count: 4)) }
        let a = Int(rgba[3])
        func channel(_ i: Int) -> Int { a == 0 ? 0 : min(255, (Int(rgba[i]) * 255 + a / 2) / a) }
        let r = channel(0), g = channel(1), b = channel(2)
        hex = String(format: "#%02X%02X%02X%02X", r, g, b, a)
        swatch = Color(.sRGB, red: Double(r) / 255, green: Double(g) / 255,
                       blue: Double(b) / 255, opacity: Double(a) / 255)
    }
}

// View points per image pixel. The same transform drives rendering, zoom
// anchoring, and the top-left-based readout, including on Retina displays.
private struct ImageLens {
    private var size = CGSize(width: 1, height: 1)
    private var offset = CGSize.zero
    private var manual: CGFloat?
    private(set) var viewport = CGSize.zero

    private var fitScale: CGFloat {
        min(max(1, viewport.width - 24) / size.width, max(1, viewport.height - 76) / size.height)
    }
    var scale: CGFloat { manual ?? fitScale }
    private var center: CGPoint { CGPoint(x: viewport.width / 2, y: (viewport.height - 52) / 2) }
    var rect: CGRect {
        let width = size.width * scale, height = size.height * scale
        return CGRect(x: center.x + offset.width - width / 2, y: center.y + offset.height - height / 2,
                      width: width, height: height)
    }

    func pixel(at point: CGPoint) -> CGPoint? {
        let bounds = rect
        guard bounds.contains(point) else { return nil }
        return CGPoint(x: min(size.width - 1, floor((point.x - bounds.minX) / scale)),
                       y: min(size.height - 1, floor((point.y - bounds.minY) / scale)))
    }

    mutating func configure(_ image: CGImage) {
        size = CGSize(width: image.width, height: image.height)
        fit()
    }

    mutating func fit() { manual = nil; offset = .zero }

    mutating func resize(_ newSize: CGSize) {
        viewport = newSize
        pan(.zero)
    }

    mutating func zoom(to proposed: CGFloat, about anchor: CGPoint? = nil) {
        let next = min(max(fitScale, 128), max(min(fitScale, 0.02), proposed))
        let point = anchor ?? center
        let delta = 1 - next / scale
        manual = next
        pan(CGSize(width: (point.x - center.x - offset.width) * delta,
                   height: (point.y - center.y - offset.height) * delta))
    }

    mutating func pan(_ delta: CGSize) {
        let x = max(0, (size.width * scale - viewport.width + 24) / 2)
        let y = max(0, (size.height * scale - viewport.height + 76) / 2)
        offset.width = min(x, max(-x, offset.width + delta.width))
        offset.height = min(y, max(-y, offset.height + delta.height))
    }
}

// All pointer events use the same flipped coordinates as the SwiftUI canvas.
private struct ImagePointer: NSViewRepresentable {
    let divider: CGFloat?
    let moveDivider: (CGFloat) -> Void
    let onHover: (CGPoint?) -> Void
    let onClick: (CGPoint) -> Void
    let onPan: (CGSize) -> Void
    let onZoom: (CGFloat, CGPoint) -> Void

    func makeNSView(context: Context) -> Receiver { Receiver() }
    func updateNSView(_ nsView: Receiver, context: Context) { nsView.events = self }

    final class Receiver: NSView {
        var events: ImagePointer?
        private var last: CGPoint?
        private var dragging = false
        private var sliding = false
        private var tracking: NSTrackingArea?
        override var isFlipped: Bool { true }

        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let tracking { removeTrackingArea(tracking) }
            let area = NSTrackingArea(rect: .zero, options: [.inVisibleRect, .activeInKeyWindow,
                                      .mouseMoved, .mouseEnteredAndExited], owner: self, userInfo: nil)
            addTrackingArea(area)
            tracking = area
        }

        override func resetCursorRects() { addCursorRect(bounds, cursor: .crosshair) }

        private func location(_ event: NSEvent) -> CGPoint { convert(event.locationInWindow, from: nil) }
        override func mouseEntered(with event: NSEvent) { events?.onHover(location(event)) }
        override func mouseMoved(with event: NSEvent) { events?.onHover(location(event)) }
        override func mouseExited(with event: NSEvent) { events?.onHover(nil) }

        override func mouseDown(with event: NSEvent) {
            dragging = false
            let point = location(event)
            last = point
            sliding = events?.divider.map { abs(point.x - bounds.width * $0) < 12 } ?? false
        }

        override func mouseDragged(with event: NSEvent) {
            guard let last else { return }
            let point = location(event)
            let delta = CGSize(width: point.x - last.x, height: point.y - last.y)
            guard dragging || hypot(delta.width, delta.height) > 2 else { return }
            dragging = true
            if sliding {
                events?.moveDivider(min(1, max(0, point.x / max(1, bounds.width))))
            } else {
                events?.onPan(delta)
            }
            events?.onHover(point)
            self.last = point
        }

        override func mouseUp(with event: NSEvent) {
            if !dragging { events?.onClick(location(event)) }
            last = nil
        }

        override func magnify(with event: NSEvent) {
            events?.onZoom(max(0.1, 1 + event.magnification), location(event))
        }

        override func scrollWheel(with event: NSEvent) {
            let delta = event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 0.008 : 0.14)
            events?.onZoom(exp(min(1, max(-1, delta))), location(event))
        }
    }
}
