import SwiftUI
import AppKit
import ImageIO

struct DependencyMap: View {
    let graph: Projection
    let coloring: Coloring
    let selected: Int?
    let select: (Int) -> Void
    let expand: (Int) -> Void

    @ViewState private var geometry = GeometryCache()
    @ViewState private var sequence = true
    @ViewState fileprivate var jump = 0

    var body: some View {
        if graph.nodes.isEmpty {
            ContentUnavailableView("No Visible Passes", systemImage: "point.3.connected.trianglepath.dotted",
                                   description: Text("Check the selected frame and filters."))
        } else {
            let peak = graph.nodes.lazy.compactMap(\.gpuNS).max() ?? 0
            VStack(spacing: 0) {
                HStack {
                    ViewThatFits(in: .horizontal) {
                        layoutPicker.pickerStyle(.segmented).fixedSize()
                        layoutPicker.pickerStyle(.menu)
                    }
                    Spacer(minLength: 4)
                    if sequence { navigation }
                }.padding(.horizontal, 12).padding(.vertical, 8)
                Divider()
                if sequence {
                    PassSequence(map: self, peak: peak)
                } else {
                    let layout = geometry.layout(for: graph)
                    GeometryReader { proxy in
                        MapSurface(map: self, layout: layout, size: proxy.size, peak: peak)
                    }
                }
            }
        }
    }

    private var layoutPicker: some View {
        Picker("Graph layout", selection: $sequence) {
            Text("Sequence").tag(true)
            Text("Dependencies").tag(false)
        }.labelsHidden()
    }

    private var navigation: some View {
        let current = selected.flatMap { graph.position[$0] }
        return HStack(spacing: 6) {
            Button("First Node", systemImage: "backward.end") { reveal(graph.nodes.first?.id) }
                .help("First visible node (Home)")
            Button("Previous Node", systemImage: "chevron.left") { step(-1) }
                .disabled(current == 0).help("Previous visible node (↑)")
            Text("\((current ?? -1) + 1) of \(graph.nodes.count)")
                .font(.callout).monospacedDigit().foregroundStyle(.secondary).fixedSize()
            Button("Next Node", systemImage: "chevron.right") { step(1) }
                .disabled(current == graph.nodes.count - 1).help("Next visible node (↓)")
            Button("Last Node", systemImage: "forward.end") { reveal(graph.nodes.last?.id) }
                .help("Last visible node (End)")
        }.labelStyle(.iconOnly).buttonStyle(.borderless)
    }

    fileprivate func step(_ delta: Int) {
        if let id = graph.neighbor(of: selected, offset: delta) { select(id) }
    }

    fileprivate func reveal(_ id: Int?) {
        guard let id else { return }
        if selected == id { jump += 1 }
        else { select(id) }
    }
}

/// Recording order is a reading aid. Only the selected node's actual data
/// and sync links draw arrows. The dependency layout keeps every edge.
private struct PassSequence: View {
    let map: DependencyMap
    let peak: Int
    @FocusState private var focused: Bool
    private let pitch: CGFloat = 78

    var body: some View {
        let graph = map.graph
        let position = map.selected.flatMap { graph.position[$0] }
        let links = Set(graph.links.compactMap { link -> Arc? in
            guard link.from == map.selected || link.to == map.selected,
                  let from = graph.position[link.from], let to = graph.position[link.to] else { return nil }
            return Arc(from: from, to: to, sync: link.kind == .sync)
        })
        VStack(spacing: 0) {
            ScrollViewReader { reader in
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(graph.nodes) { node in
                            let index = graph.position[node.id] ?? 0
                            HStack(spacing: 0) {
                                Text((index + 1).formatted()).font(.caption.monospacedDigit())
                                    .foregroundStyle(index == position ? Color.accentColor : .secondary)
                                    .frame(width: 48, alignment: .trailing).accessibilityHidden(true)
                                rail(index, links: links)
                                row(node, index: index)
                            }
                            .frame(height: pitch).id(node.id)
                        }
                    }.padding(.vertical, 5).padding(.trailing, 12)
                }
                .background(Color(nsColor: .windowBackgroundColor))
                .focusable().focused($focused)
                .onKeyPress(action: key)
                .onChange(of: position, initial: true) {
                    if let id = map.selected { reader.scrollTo(id) }
                }
                .onChange(of: map.jump) {
                    if let id = map.selected { reader.scrollTo(id) }
                }
            }
            Divider()
            HStack {
                Text(graph.tracing ? "Traced inputs" : graph.presentationPinned ? "Presentation pinned last" : "Recorded order")
                    .foregroundStyle(.secondary)
                    .help("Queues can overlap. Arrows show recorded links to the selection. Solid lines show data flow and dashed lines show synchronization.")
                Spacer()
                if !graph.tracing {
                    if let id = graph.presentation {
                        if let index = graph.position[id] {
                            let node = graph.nodes[index]
                            Button(node.composed ? "Final Frame" : "Presentation", systemImage: "display") {
                                map.reveal(id)
                            }.buttonStyle(.link)
                        } else {
                            Button("Show Hidden Presentation", systemImage: "line.3.horizontal.decrease") {
                                map.select(id)
                            }.buttonStyle(.link).help("Clear filters and select the presentation")
                        }
                    } else {
                        Text("No presentation in this layer").foregroundStyle(.secondary)
                    }
                }
            }.font(.callout).padding(.horizontal, 14).padding(.vertical, 8)
        }
    }

    private func row(_ node: MapNode, index: Int) -> some View {
        let selected = node.id == map.selected
        let color = node.ink(map.coloring, peak: peak).color
        let shape = RoundedRectangle(cornerRadius: 10, style: .continuous)
        return HStack(spacing: 4) {
            Button {
                focused = true
                map.select(node.id)
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: node.symbol).font(.title3).foregroundStyle(color).frame(width: 24)
                    if let preview = node.preview {
                        CaptureImage(url: preview, maxPixels: 240)
                            .frame(width: 78, height: 48).background(.black.opacity(0.08))
                            .clipShape(.rect(cornerRadius: 5))
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(node.composed ? "Final Frame" : node.kind == "present" ? "Presentation" : node.kind.capitalized)
                                .font(.headline)
                            if let number = node.passNumber, node.members.count == 1 {
                                Text("#" + number).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                            if let label = node.gridLabel {
                                Label(label, systemImage: "square.dashed")
                                    .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                            }
                            if node.highlighted { Image(systemName: "link").foregroundStyle(Color.accentColor) }
                            if let severity = node.severity {
                                Image(systemName: severity == .note ? "info.circle" : "exclamationmark.triangle.fill")
                                    .foregroundStyle(severity == .error ? Color.red : severity == .warning ? .orange : .secondary)
                            }
                        }
                        Text(node.title).truncationMode(.middle)
                        Text(node.subtitle).font(.caption).foregroundStyle(.secondary).truncationMode(.middle)
                    }
                    Spacer(minLength: 0)
                    VStack(alignment: .trailing, spacing: 3) {
                        if map.graph.tracing { Text("Frame \(String(node.frame))") }
                        if let queue = node.queue { Text("Queue " + queue) }
                        if let ns = node.gpuNS { Text(timing(ns)).foregroundStyle(.primary) }
                        Text(node.status.capitalized)
                    }.font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
                .lineLimit(1).padding(.horizontal, 12).frame(height: pitch - 8)
                .contentShape(Rectangle())
            }.buttonStyle(.plain)
                .accessibilityLabel("Node \(index + 1), \(node.summary)")
                .accessibilityAddTraits(selected ? .isSelected : [])
            if node.members.count > 1 {
                Button("Expand Group", systemImage: "chevron.forward") { map.expand(node.id) }
                    .buttonStyle(.borderless).labelStyle(.iconOnly).padding(.trailing, 12)
            }
        }
        .background(selected ? Color.accentColor.opacity(0.12) : color.opacity(0.035), in: shape)
        .background(Color(nsColor: .controlBackgroundColor), in: shape)
        .overlay { shape.strokeBorder(selected ? .accentColor : color.opacity(node.highlighted ? 1 : 0.4), lineWidth: selected ? 2 : 1) }
        .help(node.summary)
    }

    private func rail(_ index: Int, links: Set<Arc>) -> some View {
        Canvas { context, size in
            let mid = size.height / 2
            let dot = CGRect(x: 12, y: mid - 3, width: 6, height: 6)
            context.fill(Path(ellipseIn: dot), with: .color(.secondary.opacity(0.45)))
            for link in links where min(link.from, link.to) <= index && max(link.from, link.to) >= index {
                let x: CGFloat = link.sync ? 8 : 21
                let y: CGFloat = mid + (link.sync ? 4 : -4)
                let start = link.from == index ? y : link.from < index ? 0 : size.height
                let end = link.to == index ? y : link.to < index ? 0 : size.height
                var line = Path()
                line.move(to: CGPoint(x: link.from == index ? size.width : x, y: start))
                line.addLine(to: CGPoint(x: x, y: start))
                line.addLine(to: CGPoint(x: x, y: end))
                if link.to == index {
                    line.addLine(to: CGPoint(x: size.width, y: y))
                    var tip = Path()
                    tip.addLines([CGPoint(x: size.width - 6, y: y - 4), CGPoint(x: size.width, y: y),
                                  CGPoint(x: size.width - 6, y: y + 4)])
                    context.fill(tip, with: .color(.accentColor))
                }
                context.stroke(line, with: .color(.accentColor), style: StrokeStyle(lineWidth: 1.5, dash: link.sync ? [4, 2] : []))
            }
        }.frame(width: 37, height: pitch).accessibilityHidden(true)
    }

    private func key(_ event: KeyPress) -> KeyPress.Result {
        guard event.modifiers.intersection([.command, .control, .option]).isEmpty else { return .ignored }
        switch event.key {
        case .leftArrow, .upArrow: map.step(-1)
        case .rightArrow, .downArrow: map.step(1)
        case .home: map.reveal(map.graph.nodes.first?.id)
        case .end: map.reveal(map.graph.nodes.last?.id)
        case .return: if let id = map.selected { map.expand(id) }
        default: return .ignored
        }
        return .handled
    }
}

// A change of selection, highlighting or palette doesn't change the routing.
private final class GeometryCache {
    private var cached: Diagram?

    func layout(for graph: Projection) -> Diagram {
        if let cached, cached.links == graph.links,
           cached.ids.elementsEqual(graph.nodes.lazy.map(\.id)) { return cached }
        let diagram = Diagram(graph)
        cached = diagram
        return diagram
    }
}

private struct Arc: Hashable {
    let from: Int
    let to: Int
    let sync: Bool
}

private struct Wire {
    let arc: Arc
    let path: Path
    let tip: CGPoint
    let bounds: CGRect

    init(_ arc: Arc, positions: [CGPoint]) {
        self.arc = arc
        let a = positions[arc.from], b = positions[arc.to]
        let offset: CGFloat = arc.sync ? 10 : -10
        let start = CGPoint(x: a.x + offset, y: a.y + Diagram.height / 2)
        let end = CGPoint(x: b.x + offset, y: b.y - Diagram.height / 2)
        tip = end
        var line = Path()
        line.move(to: start)
        if b.y - a.y == Diagram.pitchY {
            let mid = (start.y + end.y) / 2
            line.addCurve(to: end, control1: CGPoint(x: start.x, y: mid), control2: CGPoint(x: end.x, y: mid))
        } else {
            // Return paths and skipped ranks use the gutters, never the card interiors.
            let side: CGFloat = b.x < a.x ? -1 : 1
            let x = a.x + side * Diagram.pitchX / 2 + offset / 2
            let y1 = start.y + 24 + offset / 2, y2 = end.y - 24 + offset / 2
            let bend: CGFloat = y2 > y1 ? 10 : -10
            let exit: CGFloat = end.x > x ? 10 : -10
            line.addLine(to: CGPoint(x: start.x, y: y1 - 10))
            line.addQuadCurve(to: CGPoint(x: start.x + side * 10, y: y1), control: CGPoint(x: start.x, y: y1))
            line.addLine(to: CGPoint(x: x - side * 10, y: y1))
            line.addQuadCurve(to: CGPoint(x: x, y: y1 + bend), control: CGPoint(x: x, y: y1))
            line.addLine(to: CGPoint(x: x, y: y2 - bend))
            line.addQuadCurve(to: CGPoint(x: x + exit, y: y2), control: CGPoint(x: x, y: y2))
            line.addLine(to: CGPoint(x: end.x - exit, y: y2))
            line.addQuadCurve(to: CGPoint(x: end.x, y: y2 + 10), control: CGPoint(x: end.x, y: y2))
            line.addLine(to: end)
        }
        path = line
        bounds = line.boundingRect.insetBy(dx: -6, dy: -10)
    }
}

private final class Diagram {
    static let width: CGFloat = 260, height: CGFloat = 112
    static let pitchX: CGFloat = 316, pitchY: CGFloat = 184

    let ids: [Int]
    let links: [Link]
    let index: [Int: Int]
    let centers: [CGPoint]
    let rows: [[Int]]
    let wires: [Wire]
    private let batches: [(bounds: CGRect, wires: ArraySlice<Wire>)]
    let bounds: CGRect

    init(_ graph: Projection) {
        let ids = graph.nodes.map(\.id)
        let index = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($0.element, $0.offset) })
        self.ids = ids
        self.index = index
        links = graph.links
        var outgoing = Array(repeating: [Int](), count: ids.count)
        var pending = Array(repeating: 0, count: ids.count)
        var arcs = [Arc](), seen = Set<Arc>()
        for link in graph.links {
            guard let from = index[link.from], let to = index[link.to] else { continue }
            let arc = Arc(from: from, to: to, sync: link.kind == .sync)
            guard seen.insert(arc).inserted else { continue }
            arcs.append(arc)
            outgoing[from].append(to)
            pending[to] += 1
        }

        // Layer in dependency order, sorting siblings by the mean column of their parents.
        // Bound very wide ranks (including completely unconnected captures).
        let capacity = max(3, Int(ceil(sqrt(Double(ids.count)))))
        let degree = pending
        var columns = Array(repeating: CGFloat.zero, count: ids.count)
        var points = Array(repeating: CGPoint.zero, count: ids.count)
        var rows = [[Int]](), ready = ids.indices.filter { pending[$0] == 0 }
        var cursor = 0
        while cursor < ids.count {
            while cursor < ids.count && pending[cursor] < 0 { cursor += 1 }
            guard cursor < ids.count else { break }
            // Grouping can introduce cycles. Break ties in capture order, retaining every arc.
            if ready.isEmpty { ready.append(cursor) }
            ready.sort { columns[$0] == columns[$1] ? $0 < $1 : columns[$0] < columns[$1] }
            var next = [Int]()
            for i in stride(from: 0, to: ready.count, by: capacity) {
                let row = Array(ready[i..<min(i + capacity, ready.count)])
                for (column, n) in row.enumerated() {
                    pending[n] = -1
                    let x = CGFloat(column - row.count / 2) * Self.pitchX
                    points[n] = CGPoint(x: x, y: CGFloat(rows.count) * Self.pitchY)
                    for child in outgoing[n] where pending[child] > 0 {
                        columns[child] += x / CGFloat(degree[child])
                        pending[child] -= 1
                        if pending[child] == 0 { next.append(child) }
                    }
                }
                rows.append(row)
            }
            ready = next
        }
        self.rows = rows
        centers = points
        let wires = arcs.map { Wire($0, positions: points) }
        self.wires = wires
        // Links arrive in source order. Reject entire neighborhoods before touching paths.
        let groups = stride(from: 0, to: wires.count, by: 64).map { start in
            let batch = wires[start..<min(start + 64, wires.count)]
            return (bounds: batch.reduce(CGRect.null) { $0.union($1.bounds) }, wires: batch)
        }
        batches = groups
        var area = CGRect.null
        for point in points { area = area.union(Self.card(at: point)) }
        for group in groups { area = area.union(group.bounds) }
        bounds = area.isNull ? CGRect(x: 0, y: 0, width: 260, height: 112) : area
    }

    static func card(at point: CGPoint) -> CGRect {
        CGRect(x: point.x - width / 2, y: point.y - height / 2, width: width, height: height)
    }

    func forEachWire(in rect: CGRect, _ draw: (Wire) -> Void) {
        for batch in batches where rect.intersects(batch.bounds) {
            for wire in batch.wires where rect.intersects(wire.bounds) { draw(wire) }
        }
    }

    func visible(in rect: CGRect) -> [Int] {
        let first = max(0, Int(ceil((rect.minY - Self.height / 2) / Self.pitchY)))
        let end = min(rows.count, Int(floor((rect.maxY + Self.height / 2) / Self.pitchY)) + 1)
        guard first < end else { return [] }
        return rows[first..<end].flatMap { row in
            row.filter { abs(centers[$0].x - rect.midX) <= (rect.width + Self.width) / 2 }
        }
    }
}

private extension MapNode {
    var symbol: String {
        if members.count > 1 { return "rectangle.stack" }
        switch kind.lowercased() {
        case "draw", "render": return "triangle"
        case "dispatch", "compute": return "cpu"
        case "blit", "copy": return "square.on.square"
        case "clear": return "eraser"
        case "present": return "display"
        default: return "square.dashed"
        }
    }

    var summary: String {
        var values = [title, subtitle, kind, status]
        if composed { values.insert("Final frame", at: 0) }
        if let queue { values.append("Queue " + queue) }
        if let grid = gridDescription { values.append(grid) }
        if let gpuNS { values.append("GPU: \(timing(gpuNS))") }
        if let severity { values.append(String(describing: severity).capitalized) }
        if highlighted { values.append("Matches resource") }
        return values.filter { !$0.isEmpty }.joined(separator: ", ")
    }

    // System accents for the live appearance; fixed equivalents on the white export page.
    func ink(_ mode: Coloring, peak: Int) -> (color: Color, svg: String) {
        switch mode {
        case .type:
            switch kind.lowercased() {
            case "draw", "render": return (.blue, "#007aff")
            case "dispatch", "compute": return (.purple, "#af52de")
            case "blit", "copy": return (.teal, "#008b99")
            case "clear": return (.indigo, "#5856d6")
            case "present": return (.green, "#249548")
            default: break
            }
        case .cost:
            if let gpuNS {
                switch Double(gpuNS) / Double(max(peak, 1)) {
                case 0.75...: return (.red, "#e03830")
                case 0.4...: return (.orange, "#dc7700")
                case 0.1...: return (.teal, "#008b99")
                default: return (.blue, "#007aff")
                }
            }
        case .severity:
            switch severity {
            case .error: return (.red, "#e03830")
            case .warning: return (.orange, "#dc7700")
            case .note: return (.blue, "#007aff")
            case nil: break
            }
        }
        return (.gray, "#808089")
    }
}

private struct PassCard: View {
    let node: MapNode
    let ink: Color
    let selected: Bool
    let hovering: Bool
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 13, style: .continuous)
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 6) {
                Image(systemName: node.symbol).foregroundStyle(ink)
                Text(node.kind.capitalized).fontWeight(.medium)
                if node.members.count > 1 { Image(systemName: "chevron.forward") }
                Spacer(minLength: 0)
                if node.highlighted { Image(systemName: "link").foregroundStyle(Color.accentColor) }
                switch node.severity {
                case .error: Image(systemName: "xmark.octagon.fill").foregroundStyle(.red)
                case .warning: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                case .note: Image(systemName: "info.circle")
                case nil: EmptyView()
                }
                if let ns = node.gpuNS { Text(timing(ns)).monospacedDigit().layoutPriority(1) }
            }
            .font(.subheadline)
            HStack(spacing: 10) {
                if let url = node.preview {
                    CaptureImage(url: url, maxPixels: 320)
                        .frame(width: 76, height: 58)
                        .background(.black.opacity(0.08), in: .rect(cornerRadius: 6))
                        .clipShape(.rect(cornerRadius: 6))
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(node.title).font(.body.weight(.semibold)).truncationMode(.middle)
                    Text(node.subtitle).font(.caption).foregroundStyle(.secondary).truncationMode(.middle)
                    Text(node.status.capitalized).font(.caption.weight(.medium))
                }
            }
        }
        .lineLimit(1)
        .padding(.horizontal, 14)
        .frame(width: Diagram.width, height: Diagram.height, alignment: .leading)
        .background(ink.opacity(selected ? 0.12 : 0.045), in: shape)
        .background {
            shape.fill(Color(nsColor: .controlBackgroundColor))
                .shadow(color: .black.opacity(0.12), radius: 3, y: 1)
        }
        .overlay {
            shape.strokeBorder(outline, lineWidth: selected ? 3 : node.highlighted || hovering ? 2 : 1)
        }
    }

    private var outline: Color {
        if selected || node.highlighted { return .accentColor }
        return ink.opacity(hovering || contrast == .increased ? 1 : 0.48)
    }
}

private struct MapSurface: View {
    let map: DependencyMap
    let layout: Diagram
    let size: CGSize
    let peak: Int

    @ViewState private var scale: CGFloat = 1
    @ViewState private var center = CGPoint.zero
    @ViewState private var trackingFit = false
    @ViewState private var hover: Int?
    @FocusState private var focused: Bool
    @Environment(\.colorSchemeContrast) private var contrast

    private var selected: Int? { map.selected.flatMap { layout.index[$0] } }
    private var midpoint: CGPoint { CGPoint(x: size.width / 2, y: max(1, size.height - 52) / 2) }
    private var fitScale: CGFloat {
        min(1, max(1, size.width - 44) / layout.bounds.width, max(1, size.height - 96) / layout.bounds.height)
    }
    private var viewport: CGRect {
        CGRect(x: center.x - midpoint.x / scale, y: center.y - midpoint.y / scale,
               width: size.width / scale, height: size.height / scale)
    }
    private func screen(_ point: CGPoint) -> CGPoint {
        CGPoint(x: (point.x - center.x) * scale + midpoint.x, y: (point.y - center.y) * scale + midpoint.y)
    }
    private func hit(_ location: CGPoint) -> Int? {
        let point = CGPoint(x: viewport.minX + location.x / scale, y: viewport.minY + location.y / scale)
        return layout.visible(in: CGRect(origin: point, size: .zero)).first
    }

    var body: some View {
        let visible = layout.visible(in: viewport.insetBy(dx: -6, dy: -6))
        ZStack {
            Canvas { context, _ in
                context.translateBy(x: midpoint.x, y: midpoint.y)
                context.scaleBy(x: scale, y: scale)
                context.translateBy(x: -center.x, y: -center.y)
                drawLinks(in: &context)
                if scale < 0.6 { drawOverview(visible, in: &context) }
            }
            if scale >= 0.6 {
                ForEach(visible, id: \.self) { i in
                    let node = map.graph.nodes[i]
                    PassCard(node: node, ink: node.ink(map.coloring, peak: peak).color,
                             selected: selected == i, hovering: hover == i)
                        .scaleEffect(scale)
                        .position(screen(layout.centers[i]))
                }
            }
            MapInput(pan: pan, zoom: zoom, click: click)
                .frame(width: size.width, height: size.height)
                .help(hover.map { tooltip($0) } ?? "Drag to pan. Pinch or Command-scroll to zoom.")
                .onContinuousHover { phase in
                    if case let .active(point) = phase { hover = hit(point) } else { hover = nil }
                }
        }
        .frame(width: size.width, height: size.height)
        .background(Color(nsColor: .windowBackgroundColor))
        .clipped()
        .focusable()
        .focused($focused)
        .onKeyPress(action: key)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Dependency map, \(layout.ids.count) nodes")
        .accessibilityValue(selected.map { map.graph.nodes[$0].summary } ?? "No selection")
        .accessibilityHint("Use the arrow keys to select passes. Return expands a group.")
        .accessibilityAdjustableAction { direction in step(direction == .increment ? 1 : -1) }
        .accessibilityAction { if let selected { activate(selected) } else { step(1) } }
        .overlay(alignment: .bottom) { controls.padding(.bottom, 12) }
        .onChange(of: ObjectIdentifier(layout), initial: true) { reset() }
        .onChange(of: size) { if trackingFit { fit() } else { reveal() } }
        .onChange(of: selected) { reveal() }
    }

    private func drawLinks(in context: inout GraphicsContext) {
        let rect = viewport
        let current = selected
        let nodes = map.graph.nodes
        var paths = [Path(), Path(), Path(), Path()]
        var arrows = [Path(), Path()]
        layout.forEachWire(in: rect) { wire in
            let arc = wire.arc
            let active = arc.from == current || arc.to == current || (nodes[arc.from].highlighted && nodes[arc.to].highlighted)
            let layer = active ? 1 : 0
            paths[layer * 2 + (arc.sync ? 1 : 0)].addPath(wire.path)
            if scale >= 0.25 {
                let tip = wire.tip
                arrows[layer].move(to: tip)
                arrows[layer].addLine(to: CGPoint(x: tip.x - 4.5, y: tip.y - 9))
                arrows[layer].addLine(to: CGPoint(x: tip.x + 4.5, y: tip.y - 9))
                arrows[layer].closeSubpath()
            }
        }
        for layer in 0...1 {
            let ink: Color = layer == 1 ? .accentColor : .primary.opacity(contrast == .increased ? 0.8 : 0.4)
            let width = max(layer == 1 ? 2.8 : 1.6, 0.8 / scale)
            context.stroke(paths[layer * 2], with: .color(ink), lineWidth: width)
            let dash: [CGFloat] = [6 / min(1, scale), 4 / min(1, scale)]
            context.stroke(paths[layer * 2 + 1], with: .color(ink), style: StrokeStyle(lineWidth: width, dash: dash))
            context.fill(arrows[layer], with: .color(ink))
        }
    }

    // At overview scales don't instantiate thousands of views or start thumbnail decodes.
    private func drawOverview(_ visible: [Int], in context: inout GraphicsContext) {
        for i in visible {
            let node = map.graph.nodes[i]
            let rect = Diagram.card(at: layout.centers[i])
            let shape = Path(roundedRect: rect, cornerRadius: 13)
            let ink = node.ink(map.coloring, peak: peak).color
            context.fill(shape, with: .color(Color(nsColor: .controlBackgroundColor)))
            context.fill(shape, with: .color(ink.opacity(scale < 0.3 ? 0.65 : 0.18)))
            let emphasized = selected == i || node.highlighted
            context.stroke(shape, with: .color(emphasized ? .accentColor : ink), lineWidth: (emphasized ? 3 : 1) / scale)
            if scale >= 0.3 {
                let title = Text(node.title).font(.system(size: 10 / scale, weight: .semibold))
                context.draw(title, in: rect.insetBy(dx: 14, dy: 14))
            }
        }
    }

    private func tooltip(_ i: Int) -> String {
        guard map.graph.nodes.indices.contains(i) else { return "" }
        let node = map.graph.nodes[i]
        return node.summary + (node.members.count > 1 ? "\nDouble-click to expand" : "")
    }

    private func reset() {
        hover = nil
        if fitScale >= 0.7 { fit(); return }
        trackingFit = false
        scale = 1
        let point = layout.centers[selected ?? 0]
        let area = layout.bounds
        let dx = min(area.width / 2, max(0, midpoint.x - 22))
        let dy = min(area.height / 2, max(0, midpoint.y - 22))
        center = CGPoint(x: min(max(point.x, area.minX + dx), area.maxX - dx),
                         y: min(max(point.y, area.minY + dy), area.maxY - dy))
    }

    private func fit() {
        trackingFit = true
        scale = fitScale
        center = CGPoint(x: layout.bounds.midX, y: layout.bounds.midY)
    }

    private func reveal() {
        guard let selected else { return }
        let point = screen(layout.centers[selected])
        if abs(point.x - midpoint.x) + Diagram.width * scale / 2 > midpoint.x ||
            abs(point.y - midpoint.y) + Diagram.height * scale / 2 > midpoint.y {
            center = layout.centers[selected]
            trackingFit = false
        }
    }

    private func focus(_ i: Int) {
        trackingFit = false
        scale = max(scale, 1)
        center = layout.centers[i]
    }

    private func move(to point: CGPoint) {
        hover = nil
        trackingFit = false
        let bounds = layout.bounds
        center = CGPoint(x: min(max(point.x, bounds.minX), bounds.maxX),
                         y: min(max(point.y, bounds.minY), bounds.maxY))
    }

    private func pan(_ delta: CGSize) {
        move(to: CGPoint(x: center.x - delta.width / scale, y: center.y - delta.height / scale))
    }

    private func zoom(_ factor: CGFloat, at anchor: CGPoint) {
        let next = min(3, max(min(fitScale, 0.15), scale * factor))
        let shift = 1 / scale - 1 / next
        move(to: CGPoint(x: center.x + (anchor.x - midpoint.x) * shift,
                         y: center.y + (anchor.y - midpoint.y) * shift))
        scale = next
    }

    private func click(_ point: CGPoint, count: Int) {
        focused = true
        guard let i = hit(point) else {
            if count == 2 { fit() }
            return
        }
        map.select(layout.ids[i])
        if count == 2 { activate(i) }
    }

    private func activate(_ i: Int) {
        if map.graph.nodes[i].members.count > 1 { map.expand(layout.ids[i]) } else { focus(i) }
    }

    private func step(_ delta: Int) {
        let i = selected.map { $0 + delta } ?? (delta > 0 ? 0 : layout.ids.count - 1)
        if layout.ids.indices.contains(i) { map.select(layout.ids[i]) }
    }

    private func key(_ event: KeyPress) -> KeyPress.Result {
        guard event.modifiers.intersection([.command, .control, .option]).isEmpty else { return .ignored }
        switch event.key {
        case .leftArrow: step(-1)
        case .rightArrow: step(1)
        case .upArrow, .downArrow:
            let delta = event.key == .upArrow ? -1 : 1
            guard let selected else { step(delta); return .handled }
            let point = layout.centers[selected]
            let row = Int(point.y / Diagram.pitchY) + delta
            if layout.rows.indices.contains(row), let i = layout.rows[row].min(by: {
                abs(layout.centers[$0].x - point.x) < abs(layout.centers[$1].x - point.x)
            }) { map.select(layout.ids[i]) }
        case .return: if let selected { activate(selected) }
        case .space: if let selected { focus(selected) }
        case "0": fit()
        case "1": zoom(1 / scale, at: midpoint)
        case "-": zoom(0.8, at: midpoint)
        case "+", "=": zoom(1.25, at: midpoint)
        default: return .ignored
        }
        return .handled
    }

    private func control(_ label: String, _ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol).frame(width: 26, height: 26).contentShape(Rectangle())
        }
        .accessibilityLabel(label).help(label)
    }

    private var controls: some View {
        HStack(spacing: 2) {
            control("Zoom Out", "minus") { zoom(0.8, at: midpoint) }
                .keyboardShortcut("-").disabled(scale <= min(fitScale, 0.15))
            Button { zoom(1 / scale, at: midpoint) } label: {
                Text(scale < 0.01 ? "<1%" : Double(scale).formatted(.percent.precision(.fractionLength(0))))
                    .monospacedDigit().frame(minWidth: 42, minHeight: 26)
            }
            .accessibilityLabel("Actual Size").accessibilityValue(Double(scale).formatted(.percent))
            .help("Actual Size (1)")
            control("Zoom In", "plus") { zoom(1.25, at: midpoint) }
                .keyboardShortcut("+").disabled(scale >= 3)
            Divider().frame(height: 16).padding(.horizontal, 4)
            control("Zoom to Fit", "arrow.up.left.and.arrow.down.right", action: fit)
                .keyboardShortcut("0")
            control("Focus Selection", "scope") { if let selected { focus(selected) } }
                .disabled(selected == nil)
        }
        .buttonStyle(.borderless)
        .controlSize(.regular)
        .padding(.horizontal, 9).padding(.vertical, 4)
        .mapControlMaterial()
    }
}

private extension View {
    @ViewBuilder func mapControlMaterial() -> some View {
        if #available(macOS 26, *) { glassEffect(.regular, in: Capsule()) }
        else { background(.regularMaterial, in: Capsule()) }
    }
}

// Keep momentum, wheel deltas and pinch anchors local to the map, including in split views.
private struct MapInput: NSViewRepresentable {
    let pan: (CGSize) -> Void
    let zoom: (CGFloat, CGPoint) -> Void
    let click: (CGPoint, Int) -> Void

    func makeNSView(context: Context) -> Surface { Surface() }
    func updateNSView(_ view: Surface, context: Context) { view.input = self }

    final class Surface: NSView {
        var input: MapInput?
        private var last = CGPoint.zero
        private var dragging = false
        override var isFlipped: Bool { true }

        private func location(_ event: NSEvent) -> CGPoint { convert(event.locationInWindow, from: nil) }

        override func mouseDown(with event: NSEvent) {
            last = location(event)
            dragging = false
        }

        override func mouseDragged(with event: NSEvent) {
            let point = location(event)
            let delta = CGSize(width: point.x - last.x, height: point.y - last.y)
            guard dragging || hypot(delta.width, delta.height) > 3 else { return }
            dragging = true
            NSCursor.closedHand.set()
            last = point
            input?.pan(delta)
        }

        override func mouseUp(with event: NSEvent) {
            if dragging { NSCursor.arrow.set() }
            else { input?.click(location(event), event.clickCount) }
        }

        override func scrollWheel(with event: NSEvent) {
            let unit: CGFloat = event.hasPreciseScrollingDeltas ? 1 : 16
            let delta = CGSize(width: event.scrollingDeltaX * unit, height: event.scrollingDeltaY * unit)
            if event.modifierFlags.contains(.command) {
                input?.zoom(exp(delta.height / 220), location(event))
            } else { input?.pan(delta) }
        }

        override func magnify(with event: NSEvent) {
            input?.zoom(1 + event.magnification, location(event))
        }
    }
}

extension DependencyMap {
    nonisolated static func svg(_ graph: Projection, coloring: Coloring) -> String {
        let diagram = Diagram(graph)
        let peak = graph.nodes.lazy.compactMap(\.gpuNS).max() ?? 0
        let bounds = diagram.bounds.insetBy(dx: -24, dy: -24)
        let width = Int(bounds.width), height = Int(bounds.height)
        var svg = """
        <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="\(width)" height="\(height)" viewBox="\(Int(bounds.minX)) \(Int(bounds.minY)) \(width) \(height)" font-family="-apple-system, system-ui, sans-serif" font-size="12" fill="#202024">
        <title>Frame dependencies · \(graph.nodes.count) nodes</title>
        <desc>Solid arrows: data flow. Dashed arrows: synchronization. Colored by \(coloring.rawValue).</desc>
        <rect x="\(Int(bounds.minX))" y="\(Int(bounds.minY))" width="\(width)" height="\(height)" fill="#f5f5f7"/>
        <defs>
        <marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0 0 L9 5 L0 10Z" fill="#62626c"/></marker>
        """
        var images = [URL: Int]()
        for url in graph.nodes.lazy.compactMap(\.preview) where images[url] == nil {
            let id = images.count
            images[url] = -1
            guard let image = PreviewDecoder.image(url, maxPixels: 152) else { continue }
            let data = NSMutableData()
            guard let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil) else { continue }
            CGImageDestinationAddImage(destination, image, nil)
            guard CGImageDestinationFinalize(destination) else { continue }
            images[url] = id
            svg += "<image id=\"p\(id)\" width=\"76\" height=\"58\" xlink:href=\"data:image/png;base64,\((data as Data).base64EncodedString())\"/>\n"
        }
        svg += "</defs>\n"
        let details = Dictionary(grouping: graph.links) { link in
            Arc(from: link.from, to: link.to, sync: link.kind == .sync)
        }
        for wire in diagram.wires {
            let arc = wire.arc
            let source = diagram.ids[arc.from], target = diagram.ids[arc.to]
            let key = Arc(from: source, to: target, sync: arc.sync)
            let labels = details[key, default: []].map { link in
                [link.resource, link.version.map { "v\($0)" }, link.evidence].compactMap { $0 }.joined(separator: " · ")
            }
            let category = arc.sync ? "Synchronization" : "Data flow"
            let dash = arc.sync ? " stroke-dasharray=\"6 4\"" : ""
            svg += """
            <path d="\(wire.svgPath)" fill="none" stroke="#62626c" stroke-width="1.6"\(dash) marker-end="url(#arrow)"><title>\(category): \(xml(labels.joined(separator: "; ")))</title></path>

            """
        }
        for (i, node) in graph.nodes.enumerated() {
            let rect = Diagram.card(at: diagram.centers[i])
            let color = node.ink(coloring, peak: peak).svg
            let preview = node.preview.flatMap { images[$0] } ?? -1
            let left = preview < 0 ? 14 : 100
            let image = preview < 0 ? "" : "<use x=\"14\" y=\"40\" xlink:href=\"#p\(preview)\"/>"
            let cost = node.gpuNS.map(timing) ?? ""
            let severity = node.severity.map { " · " + String(describing: $0).capitalized } ?? ""
            let group = node.members.count > 1 ? " · Group" : ""
            let match = node.highlighted ? " · Match" : ""
            svg += """
            <g transform="translate(\(Int(rect.minX)) \(Int(rect.minY)))">
            <title>\(xml(node.summary))</title>
            <rect width="\(Int(rect.width))" height="\(Int(rect.height))" rx="13" fill="white" stroke="\(node.highlighted ? "#007aff" : color)" stroke-width="\(node.highlighted ? 3 : 1)"/>
            <circle cx="19" cy="21" r="5" fill="\(color)"/>
            <text x="30" y="25">\(xml(node.kind.capitalized + group + match, limit: 21))</text>
            <text x="246" y="25" text-anchor="end">\(xml(cost))</text>
            \(image)
            <svg x="\(left)" y="36" width="\(246-left)" height="66" overflow="hidden">
            <text y="16" font-size="14" font-weight="600">\(xml(node.title, limit: (246-left)/8))</text>
            <text y="37" fill="#595963">\(xml(node.subtitle, limit: (246-left)/7))</text>
            <text y="58" font-weight="500">\(xml(node.status.capitalized + severity))</text>
            </svg></g>

            """
        }
        return svg + "</svg>"
    }

    private nonisolated static func xml(_ text: String, limit: Int? = nil) -> String {
        var value = text
        if let limit, text.count > limit { value = String(text.prefix(limit - 1)) + "…" }
        value.unicodeScalars.removeAll { $0.value < 32 || $0.value == 0xfffe || $0.value == 0xffff }
        return value.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;").replacingOccurrences(of: "'", with: "&apos;")
    }
}

private extension Wire {
    var svgPath: String {
        func xy(_ p: CGPoint) -> String { "\(Int(p.x)) \(Int(p.y))" }
        var result = ""
        path.forEach { element in
            switch element {
            case let .move(point): result += "M\(xy(point))"
            case let .line(point): result += "L\(xy(point))"
            case let .quadCurve(point, control): result += "Q\(xy(control)) \(xy(point))"
            case let .curve(point, a, b): result += "C\(xy(a)) \(xy(b)) \(xy(point))"
            case .closeSubpath: result += "Z"
            @unknown default: break
            }
        }
        return result
    }
}
