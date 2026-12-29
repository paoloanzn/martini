import SwiftUI

// The command-line SDK declares the State macro without its companion Xcode plug-in.
typealias ViewState<Value> = SwiftUI.State<Value>

@MainActor func copyText(_ text: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(text, forType: .string)
}

@MainActor @Observable
private final class Workspace {
    let session = RunSession()
    var scheme: Scheme {
        didSet {
            if let index = schemes.firstIndex(where: { $0.id == scheme.id }) { schemes[index] = scheme }
            else { schemes.append(scheme) }
            let defaults = UserDefaults.standard
            defaults.set(try? JSONEncoder().encode(schemes), forKey: "schemes")
            defaults.set(scheme.id.uuidString, forKey: "selectedScheme")
            refresh()
        }
    }
    private(set) var schemes: [Scheme]
    private(set) var plan: LaunchPlan
    var page: Page = .general
    var search = ""
    var modified = false
    var inspector = true
    var console = false
    var preview = false
    var renaming = false
    var deleting = false
    var proposedName = ""
    var error: String?
    @ObservationIgnored private var runName = LaunchPlan.runName()

    init() {
        let defaults = UserDefaults.standard
        let stored = defaults.data(forKey: "schemes").flatMap { try? JSONDecoder().decode([Scheme].self, from: $0) } ?? []
        var selected = stored.first { $0.id.uuidString == defaults.string(forKey: "selectedScheme") } ?? stored.first ?? Scheme()
        if stored.isEmpty { selected.importPaths(ProcessInfo.processInfo.environment) }
        scheme = selected
        schemes = stored.isEmpty ? [selected] : stored
        plan = LaunchPlan(selected, runName: runName)
    }

    var command: String { session.running ? session.executedScript : plan.script }
    var canCopy: Bool { session.running || plan.issues.isEmpty }

    func refresh() { plan = LaunchPlan(scheme, runName: runName) }

    func show(_ destination: Page) {
        search = ""
        modified = false
        page = destination
    }

    func rename() {
        proposedName = scheme.name
        renaming = true
    }

    func duplicate() {
        var copy = scheme
        copy.id = UUID()
        copy.name += " Copy"
        var index = 2
        while schemes.contains(where: { $0.name == copy.name }) {
            copy.name = "\(scheme.name) Copy \(index)"
            index += 1
        }
        scheme = copy
        rename()
    }

    func delete() {
        guard schemes.count > 1 else { return }
        schemes.removeAll { $0.id == scheme.id }
        scheme = schemes[0]
    }

    func resolve(_ issue: Issue) {
        show(issue.page)
        guard let field = issue.field else { return }
        let kind: PathRow.Kind
        if field == \.unit && scheme.action == .translate { kind = .output }
        else if field == \.unit || field == \.exe { kind = .file }
        else { kind = .folder }
        if let path = PathRow.choose(issue.message, kind: kind, current: scheme[keyPath: field]) {
            scheme[keyPath: field] = path
        }
    }

    func start(buildOnly: Bool = false) {
        guard !session.running else { return }
        var selected = scheme
        if buildOnly { selected.action = .build }
        let current = LaunchPlan(selected, runName: runName)
        if let issue = current.issues.first {
            inspector = true
            refresh()
            resolve(issue)
            if buildOnly && issue.field == nil { error = issue.message }
            return
        }
        console = true
        preview = false
        Task {
            await session.run(current)
            runName = LaunchPlan.runName()
            refresh()
        }
    }

    func openCapture() {
        Task {
            do { try await session.showInFrameGraph() }
            catch { self.error = "Unable to open the capture. Build the viewer with ./frame_graph/build-app.sh.\n\n\(error.localizedDescription)" }
        }
    }
}

private final class LauncherDelegate: NSObject, NSApplicationDelegate {
    weak var session: RunSession?

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let session, session.running else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "Stop the current task and quit?"
        alert.informativeText = "Martini is still running. Stopping now can leave a capture incomplete."
        alert.addButton(withTitle: "Stop and Quit")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
        session.stop()
        Task {
            while session.running { try? await Task.sleep(for: .milliseconds(100)) }
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

@main
struct MartiniLauncher: App {
    @NSApplicationDelegateAdaptor(LauncherDelegate.self) private var delegate
    @ViewState private var work = Workspace()

    var body: some Scene {
        Window("Martini Launcher", id: "launcher") {
            LauncherWindow(work: work)
                .frame(minWidth: 920, minHeight: 580)
                .onAppear { delegate.session = work.session }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    work.refresh()
                }
        }
        .defaultSize(width: 1190, height: 785)
        .windowToolbarStyle(.unified)
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(.presented)
        .commands {
            SidebarCommands()
            InspectorCommands()
            CommandGroup(replacing: .newItem) {
                Button("Duplicate Scheme…") { work.duplicate() }.keyboardShortcut("d", modifiers: [.command, .shift]).disabled(work.session.running)
                Button("Rename Scheme…") { work.rename() }.disabled(work.session.running)
            }
            CommandMenu("Product") {
                Button("Run") { work.start() }.keyboardShortcut("r").disabled(work.session.running)
                Button("Stop") { work.session.stop() }.keyboardShortcut(".").disabled(!work.session.running)
                Button("Build") { work.start(buildOnly: true) }.keyboardShortcut("b").disabled(work.session.running)
                Divider()
                Button("Show Command") { work.console = true; work.preview = true }.keyboardShortcut("l", modifiers: [.command, .shift])
                Button("Copy Command") { copyText(work.command) }.disabled(!work.canCopy)
                Button("Toggle Console") { work.console.toggle() }.keyboardShortcut("y", modifiers: [.command, .shift])
                Button("Clear Console") { work.session.clear() }.keyboardShortcut("k")
                Divider()
                Button("Open in Frame Graph") { work.openCapture() }.disabled(!work.session.hasCapture || work.session.running)
            }
        }
    }
}

private struct LauncherWindow: View {
    @Bindable var work: Workspace
    private var session: RunSession { work.session }

    var body: some View {
        NavigationSplitView {
            List(selection: Binding(get: { work.modified || !work.search.isEmpty ? nil : work.page },
                                    set: { if let page = $0 { work.show(page) } })) {
                pages("Scheme", [.general, .build, .pipelines])
                pages("Runtime", [.display, .input, .graphics, .shaders, .memory, .host])
                pages("Diagnostics", [.telemetry, .tracing, .debug, .environment])
            }
            .listStyle(.sidebar)
            .navigationTitle("Martini")
            .safeAreaInset(edge: .bottom) {
                Toggle(isOn: $work.modified) {
                    Label("Modified Flags", systemImage: work.modified ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                    Spacer()
                    Text("\(work.scheme.flags.count)").monospacedDigit()
                }
                .toggleStyle(.button).buttonStyle(.borderless)
                .foregroundStyle(work.modified ? Color.accentColor : .secondary)
                .padding(.horizontal, 15).padding(.bottom, 12)
                .help("Filter the editor to modified runtime flags")
            }
            .navigationSplitViewColumnWidth(min: 177, ideal: 209, max: 290)
        } detail: {
            VSplitView {
                SchemeEditor(scheme: $work.scheme, page: work.page, search: work.search, modified: work.modified)
                    .frame(minWidth: 420, minHeight: 235, maxHeight: .infinity)
                    .disabled(session.running)
                if work.console { Console(work: work).frame(minHeight: 130, idealHeight: 216) }
            }
            .navigationTitle(work.modified ? "Modified Flags" : !work.search.isEmpty ? "Search Results" : work.page.rawValue)
            .searchable(text: $work.search, prompt: "Find Setting")
            .inspector(isPresented: $work.inspector) {
                LaunchInspector(work: work).inspectorColumnWidth(min: 242, ideal: 285, max: 430)
            }
            .toolbar { tools }
        }
        .alert("Rename Scheme", isPresented: $work.renaming) {
            TextField("Scheme name", text: $work.proposedName)
            Button("Cancel", role: .cancel) {}
            Button("Rename") { work.scheme.name = work.proposedName.trimmingCharacters(in: .whitespacesAndNewlines) }
                .disabled(work.proposedName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                          work.schemes.contains { $0.id != work.scheme.id && $0.name == work.proposedName.trimmingCharacters(in: .whitespacesAndNewlines) })
        }
        .alert("Delete “\(work.scheme.name)”?", isPresented: $work.deleting) {
            Button("Delete Scheme", role: .destructive) { work.delete() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("This removes the scheme’s settings. Files and captures are kept.") }
        .alert("Martini Launcher", isPresented: Binding(get: { work.error != nil }, set: { if !$0 { work.error = nil } })) {
            Button("OK") { work.error = nil }
        } message: { Text(work.error ?? "") }
    }

    private func pages(_ label: String, _ items: [Page]) -> some View {
        Section(label) {
            ForEach(items, id: \.self) { item in
                let overrides = FlagGroup.all.filter { $0.page == item }.flatMap(\.flags).filter { work.scheme.flags[$0.id] != nil }.count
                Label(item.rawValue, systemImage: item.symbol).tag(item).badge(overrides)
            }
        }
    }

    @ToolbarContentBuilder private var tools: some ToolbarContent {
        ToolbarItemGroup(placement: .navigation) {
            Button("Run", systemImage: "play.fill") { work.start() }
                .disabled(session.running).help("\(work.scheme.action.rawValue) (⌘R)")
            Button("Stop", systemImage: "stop.fill") { session.stop() }
                .disabled(!session.running || session.stopping).help("Stop (⌘.)")
        }
        ToolbarItem(placement: .principal) {
            HStack(spacing: 6) {
                Menu {
                    Picker("Scheme", selection: Binding(get: { work.scheme.id }, set: { id in
                        if let selected = work.schemes.first(where: { $0.id == id }) { work.scheme = selected }
                    })) {
                        ForEach(work.schemes) { Text($0.name).tag($0.id) }
                    }.pickerStyle(.inline)
                    Divider()
                    Button("Duplicate Scheme…", systemImage: "plus.square.on.square") { work.duplicate() }
                    Button("Rename Scheme…", systemImage: "pencil") { work.rename() }
                    Button("Delete Scheme…", systemImage: "trash", role: .destructive) { work.deleting = true }
                        .disabled(work.schemes.count == 1)
                } label: {
                    Label(work.scheme.name, systemImage: "square.stack.3d.up.fill")
                        .labelStyle(.titleAndIcon).lineLimit(1).truncationMode(.middle).frame(maxWidth: 170)
                }.help("Manage schemes")
                Image(systemName: "chevron.right").font(.caption2.weight(.bold)).foregroundStyle(.tertiary)
                Menu {
                    Picker("Action", selection: $work.scheme.action) {
                        ForEach(Action.allCases, id: \.self) { action in
                            Label(action.rawValue, systemImage: action.symbol).tag(action)
                        }
                    }.pickerStyle(.inline)
                } label: { Text(work.scheme.action.rawValue).lineLimit(1) }.help("Choose the action to run")
            }
            .menuStyle(.borderlessButton).menuIndicator(.hidden)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 8)
            .disabled(session.running)
        }
        ToolbarItemGroup(placement: .primaryAction) {
            Button("Console", systemImage: "rectangle.bottomthird.inset.filled") { work.console.toggle() }
                .help("Show or hide console (⇧⌘Y)")
            Button("Inspector", systemImage: "sidebar.trailing") { work.inspector.toggle() }
                .help("Show or hide inspector")
        }
    }
}

private struct LaunchInspector: View {
    let work: Workspace
    private var session: RunSession { work.session }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Text("Launch Plan").font(.headline)
                    Spacer()
                    Button("Show Command", systemImage: "terminal") { work.console = true; work.preview = true }
                        .help("Show command (⇧⌘L)")
                    Button("Copy Command", systemImage: "doc.on.doc") { copyText(work.command) }
                        .disabled(!work.canCopy).help("Copy zsh command")
                }.labelStyle(.iconOnly).buttonStyle(.borderless)
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(Array(work.plan.steps.enumerated()), id: \.offset) { _, step in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Image(systemName: step.program == "cmake" ? "hammer" : work.scheme.action.symbol)
                                .foregroundStyle(Color.accentColor).frame(width: 16)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(step.name).fontWeight(.medium)
                                Text((step.program as NSString).lastPathComponent).font(.system(.caption, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                if !work.plan.issues.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 10) {
                        Label("Setup Required", systemImage: "exclamationmark.triangle.fill")
                            .symbolRenderingMode(.multicolor).font(.headline)
                        ForEach(Array(work.plan.issues.enumerated()), id: \.offset) { _, issue in
                            Button {
                                work.resolve(issue)
                            } label: {
                                HStack(alignment: .firstTextBaseline) {
                                    if let field = issue.field {
                                        Image(systemName: field == \.exe || field == \.unit ? "doc" : "folder")
                                            .foregroundStyle(.secondary).frame(width: 16)
                                    }
                                    Text(issue.message).multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
                                    Spacer()
                                    Image(systemName: "chevron.right").font(.caption2.weight(.bold)).foregroundStyle(.tertiary)
                                }.contentShape(.rect)
                            }.buttonStyle(.plain).help(issue.field == nil ? "Go to \(issue.page.rawValue)" : "Choose \(issue.message.lowercased())…")
                        }
                    }
                }
                Divider()
                summary
                if !work.scheme.flags.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 9) {
                        HStack {
                            Text("Modified Flags").font(.headline)
                            Spacer()
                            Button("Edit") { work.search = ""; work.modified = true }.buttonStyle(.link)
                        }
                        ForEach(work.scheme.flags.keys.sorted(), id: \.self) { key in
                            let value = work.scheme.flags[key] ?? ""
                            HStack {
                                Text(key).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                                Spacer()
                                Text(value).lineLimit(1).truncationMode(.middle)
                            }
                            .font(.system(.caption, design: .monospaced)).help("MARTINI_\(key)=\(value)")
                        }
                    }
                }
                if let result = session.result {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Last Capture").font(.headline)
                        Text(result.lastPathComponent).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle).help(result.path)
                        Button("Show in Finder", systemImage: "folder") {
                            NSWorkspace.shared.activateFileViewerSelecting([result])
                        }
                        Button("Open in Frame Graph", systemImage: "point.3.connected.trianglepath.dotted") { work.openCapture() }
                            .disabled(session.running || !session.hasCapture)
                    }.buttonStyle(.link)
                }
            }.font(.callout).padding(16).frame(maxWidth: .infinity, alignment: .leading)
        }
        .safeAreaInset(edge: .bottom) {
            HStack {
                if session.running {
                    ProgressView().controlSize(.small)
                    Text(session.status).lineLimit(1)
                    Spacer()
                    Text(session.started, style: .timer).monospacedDigit().foregroundStyle(.secondary)
                } else {
                    let ready = work.plan.issues.isEmpty
                    Image(systemName: session.failed ? "xmark.circle.fill" : ready ? "checkmark.circle.fill" : "circle.dotted")
                        .foregroundStyle(session.failed ? Color.red : ready ? .green : .secondary)
                    Text(session.status == "Ready" && !ready ? "Not Configured" : session.status)
                    Spacer()
                }
            }.font(.callout).padding(.horizontal, 16).padding(.vertical, 12)
        }
    }

    private func detail(_ name: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(name).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit().lineLimit(1).truncationMode(.middle)
        }
    }

    private var summary: some View {
        let s = work.scheme
        return VStack(alignment: .leading, spacing: 9) {
            Text("Configuration").font(.headline)
            if s.builds || s.action == .translate {
                detail("Build jobs", value: s.jobs)
            }
            if s.needsGuest || s.action == .translate {
                detail("Output", value: (s.flags["OUTPUT"] ?? "1280x720").replacingOccurrences(of: "x", with: " × "))
                detail("Render scale", value: s.flags["RENDER_SCALE"] ?? "⅔")
                detail("Upscaler", value: s.flags["UPSCALER"] ?? "6")
            }
            if s.action.measures {
                detail("Telemetry", value: s.telemetry.capitalized)
                if s.action.plays { detail("Frame graph", value: s.graph ? (s.frameCount == 1 ? "1 frame" : "\(s.frameCount) frames") : "Off") }
            }
            if s.action == .pipelines {
                detail("Discovery", value: s.discovery ? "\(s.collectionSeconds) s" : "Saved plan")
                detail("Rebuild", value: s.rebuild ? "Yes" : "No")
                detail("Cache changes", value: s.keep ? "Discard" : "Save")
            }
            detail("Architecture", value: "arm64")
        }
    }
}

private struct Console: View {
    @Bindable var work: Workspace
    private var session: RunSession { work.session }

    private var contents: String {
        if !work.preview { return session.output }
        return work.command
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Picker("Output", selection: $work.preview) {
                    Text("Console").tag(false)
                    Text("Command").tag(true)
                }.pickerStyle(.segmented).labelsHidden().fixedSize()
                Spacer()
                if session.running { ProgressView().controlSize(.small) }
                Text(session.status).foregroundStyle(session.failed ? Color.red : .secondary).lineLimit(1)
                Button("Copy", systemImage: "doc.on.doc") { copyText(contents) }
                    .help("Copy contents")
                    .disabled(work.preview && !work.canCopy)
                Button("Clear", systemImage: "trash") { session.clear() }.disabled(work.preview).help("Clear console (⌘K)")
                Button("Hide", systemImage: "chevron.down") { work.console = false }.help("Hide console")
            }.font(.callout).buttonStyle(.borderless).labelStyle(.iconOnly).controlSize(.small)
                .padding(.horizontal, 12).padding(.vertical, 6)
            Divider()
            ConsoleText(text: contents, follow: !work.preview)
        }
    }
}

private struct ConsoleText: NSViewRepresentable {
    let text: String
    let follow: Bool

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let editor = scroll.documentView as! NSTextView
        editor.isEditable = false
        editor.isRichText = false
        editor.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
        editor.textContainerInset = NSSize(width: 10, height: 8)
        editor.usesFindBar = true
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let editor = scroll.documentView as? NSTextView, editor.string != text else { return }
        let atBottom = scroll.documentVisibleRect.maxY >= editor.bounds.maxY - 5
        let appending = follow && text.hasPrefix(editor.string)
        if appending {
            let end = (editor.string as NSString).length
            editor.replaceCharacters(in: NSRange(location: end, length: 0), with: (text as NSString).substring(from: end))
        } else { editor.string = text }
        if follow && (atBottom || !appending) { editor.scrollToEndOfDocument(nil) }
        else if !follow { editor.scrollToBeginningOfDocument(nil) }
    }
}
