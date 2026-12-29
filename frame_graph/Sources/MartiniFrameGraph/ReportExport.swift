import Foundation
import ImageIO
import UniformTypeIdentifiers

enum ReportExport {
    // Both formats carry the same flat, tagged analysis records. Pass IDs are
    // capture-local; fields.pass retains the original layer-specific identifier.
    private struct Record: Encodable {
        let event: String
        let name: String?
        let payload: any Encodable

        private enum Keys: String, CodingKey { case event, name }

        func encode(to encoder: Encoder) throws {
            var keys = encoder.container(keyedBy: Keys.self)
            try keys.encode(event, forKey: .event)
            try keys.encodeIfPresent(name, forKey: .name)
            try payload.encode(to: encoder)
        }
    }

    private struct Summary: Encodable {
        let frame: Int
        let passes: Int
        let busyNS: Int?
        let differences: Int?
        var layers: [String: Int] = [:]
        var outcomes: [String: Int] = [:]
        var findings = ["note": 0, "warning": 0, "error": 0]
        var links = ["data": 0, "sync": 0]
        var crossFrameLinks = 0
        var timeline: [String: Int] = [:]
        var observations: [String] = []
        var frameStartNS: Int?
        var overlappingWork: [String: Int]?
    }

    private struct Provenance: Encodable {
        let schema = "martini.frame-analysis.v1"
        let severity = ["note", "warning", "error"] // Indexed by Finding.Severity.rawValue
        let url: URL
        let fields: Fields
        let notes: [String]
        let finalImage: URL?
        let frame: Frame
    }

    // Resolve links at the frame boundary without exporting another frame's work.
    private struct Endpoint: Encodable {
        let id: Int
        let frame: Int
        let layer: Layer
        let label: String
        let status: String
        let command: Int?
        let originalID: String?
        let tracePath: String?
    }

    static func write(_ capture: Capture, frame: Int, names: [Int: String],
                      comparison: Comparison?, referenceSources: [URL] = [], to url: URL) throws {
        let destination = url.standardizedFileURL.resolvingSymlinksInPath()
        guard !(capture.sources + referenceSources).contains(where: { $0.standardizedFileURL.resolvingSymlinksInPath() == destination }) else {
            throw CaptureError("The report would replace capture evidence. Choose a different filename.")
        }
        let html: Bool
        switch url.pathExtension.lowercased() {
        case "html": html = true
        case "jsonl": html = false
        default: throw CaptureError("Choose a .html or .jsonl report destination.")
        }
        let output = try data(capture, frame: frame, names: names, comparison: comparison, html: html)
        try output.write(to: url, options: .atomic)
    }

    static func data(_ capture: Capture, frame: Int, names: [Int: String], comparison: Comparison?, html: Bool) throws -> Data {
        guard let selected = capture.frames[frame] else { throw CaptureError("Frame \(frame) is unavailable.") }
        let ids = Set(selected.ids)
        let links = capture.links.filter { ids.contains($0.from) || ids.contains($0.to) }
        var changes = comparison
        // Unmatched reference passes have no candidate ID, but are part of the comparison.
        changes?.differences.removeAll { difference in difference.id.map { !ids.contains($0) } ?? false }
        let source = Provenance(url: capture.url, fields: capture.fields, notes: capture.notes,
                                finalImage: capture.finalImage, frame: selected)
        var summary = Summary(frame: frame, passes: selected.ids.count, busyNS: selected.busyNS,
                              differences: changes?.differences.count)
        // Preserve the analysis schema's wall-clock window for JSONL consumers.
        let window = ProfileWindow(capture, frame: frame, scope: html ? .frame : .window(1))
        if !window.anchors.isEmpty {
            summary.timeline["Encoding CPU (ns)"] = window.encodingCPU
            if html {
                summary.frameStartNS = window.begin
                summary.timeline["Frame duration (ns)"] = window.duration
                let selected = window.wallTimes
                for (key, value) in selected { summary.timeline[key + " (ns)"] = value }
                let all = ProfileWindow(capture, frame: frame, scope: .window(1)).wallTimes
                if all != selected {
                    summary.overlappingWork = Dictionary(uniqueKeysWithValues: all.map { ($0.key + " (ns)", $0.value) })
                }
            } else {
                summary.timeline["Window (ns)"] = window.duration
                if window.encoding > 0 { summary.timeline["Encoding wall union (ns)"] = window.encoding }
                if window.gpu > 0 { summary.timeline["GPU command union in window (ns)"] = window.gpu }
                if window.encoding > 0 && window.gpu > 0 { summary.timeline["Overlap (ns)"] = window.overlap }
                if let longest = window.gaps.first { summary.timeline["Largest GPU gap (ns)"] = window.spans[longest].length }
            }
            summary.observations = window.findings.filter { !capture.notes.contains($0) }
        }
        var boundary = Set<Int>()
        for id in selected.ids {
            let pass = capture.passes[id]
            summary.layers[pass.layer.rawValue, default: 0] += 1
            summary.outcomes[pass.status, default: 0] += 1
            for finding in pass.findings {
                summary.findings[source.severity[finding.severity.rawValue], default: 0] += 1
            }
            boundary.formUnion(pass.related.filter { !ids.contains($0) })
        }
        for link in links {
            summary.links[link.kind.rawValue, default: 0] += 1
            if !ids.contains(link.from) || !ids.contains(link.to) {
                boundary.insert(ids.contains(link.from) ? link.to : link.from)
                summary.crossFrameLinks += 1
            }
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var output = Data()
        func emit(_ event: String, _ payload: any Encodable, name: String? = nil) throws {
            try Task.checkCancellation()
            let line = try encoder.encode(Record(event: event, name: name, payload: payload))
            // In an HTML raw-text element even JSON strings can close the element.
            if html && line.contains(0x3c) {
                let text = String(decoding: line, as: UTF8.self)
                output.append(contentsOf: text.replacingOccurrences(of: "<", with: #"\u003C"#, options: .literal).utf8)
            } else {
                output.append(line)
            }
            output.append(0x0a)
        }

        let nonce = UUID().uuidString
        if html { output.append(contentsOf: header(nonce).utf8) }
        try emit("summary", summary)
        try emit("capture", source)
        for id in selected.ids { try emit("pass", capture.passes[id], name: names[id]) }
        for id in boundary.sorted() {
            let p = capture.passes[id]
            let endpoint = Endpoint(id: id, frame: p.frame, layer: p.layer, label: p.label, status: p.status,
                                    command: p.command, originalID: p.fields["pass"], tracePath: p.fields["trace_path"])
            try emit("endpoint", endpoint, name: names[id])
        }
        for link in links { try emit("link", link) }
        if let changes { try emit("comparison", changes) }
        if html {
            var seen = Set<URL>()
            func embed(_ url: URL?) throws {
                guard let url, url.isFileURL, seen.insert(url).inserted else { return }
                try Task.checkCancellation()
                if let image = autoreleasepool(invoking: { thumbnail(url) }) { try emit("thumbnail", image) }
            }
            try embed(selected.image)
            try embed(capture.finalImage)
            for id in selected.ids {
                let pass = capture.passes[id]
                try embed(pass.preview)
                for access in pass.accesses {
                    try embed(access.before)
                    try embed(access.after)
                }
            }
            output.append(contentsOf: viewer(nonce).utf8)
        }
        try Task.checkCancellation()
        return output
    }

    private struct Thumbnail: Encodable {
        let url: URL
        let png: Data
    }

    private static func thumbnail(_ url: URL) -> Thumbnail? {
        guard let image = PreviewDecoder.image(url, maxPixels: 192) else { return nil }
        let bytes = NSMutableData()
        guard let target = CGImageDestinationCreateWithData(bytes, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(target, image, nil)
        guard CGImageDestinationFinalize(target) else { return nil }
        return Thumbnail(url: url, png: bytes as Data)
    }

    // The browser is an offline companion. Show one hop at a time so even a
    // large frame needs no layout engine or external scripts, fonts or images.
    private static func header(_ nonce: String) -> String {
        #"""
        <!doctype html>
        <html lang="en"><head><meta charset="utf-8">
        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-\#(nonce)'; style-src 'nonce-\#(nonce)'; img-src data:; base-uri 'none'; form-action 'none'">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Martini · Frame Graph</title>
        <style nonce="\#(nonce)">
        :root { color-scheme:light dark; --bg:#f4f5f8; --card:white; --ink:#1d1d1f; --sub:#60616a;
          --rule:#d8d9df; --blue:#005fc5; --tint:#e5f1ff; --warning:#925000; --error:#bb231b }
        @media (prefers-color-scheme:dark) {
          :root { --bg:#18181a; --card:#252528; --ink:#fafafa; --sub:#b1b2bb; --rule:#414145;
            --blue:#72bcff; --tint:#193957; --warning:#ffbc5d; --error:#ff827a }
        }
        * { box-sizing:border-box; min-width:0 }
        body { margin:0; display:flex; flex-direction:column; height:100vh; height:100dvh; background:var(--bg);
          color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,system-ui,sans-serif;
          font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
        h1,h2,h3,p,figure,dl { margin:0 }
        h1 { font-size:17px } h2 { font-size:20px; letter-spacing:-.02em }
        h3,small { font-size:12px; color:var(--sub) }
        h3 { margin:0 0 7px; font-weight:600; text-transform:uppercase; letter-spacing:.06em }
        small,strong,img { display:block }
        button,select,input { font:inherit; color:inherit; padding:6px 10px; text-align:left; border-radius:8px;
          border:1px solid var(--rule); background:var(--card); overflow-wrap:anywhere }
        button,select,summary { cursor:pointer }
        button:enabled:hover,summary:hover { color:var(--blue) }
        :focus-visible { outline:3px solid var(--blue); outline-offset:1px }
        button:disabled { opacity:.5; cursor:default }
        .row,header { display:flex; align-items:center; gap:9px; flex-wrap:wrap }
        header { padding:12px 18px; border-bottom:1px solid var(--rule); background:var(--card) }
        #counts,#layers { flex:1 }
        .workspace { flex:1; min-height:0; display:grid; grid-template-columns:clamp(280px,25%,360px) 1fr }
        nav { border-right:1px solid var(--rule); display:flex; flex-direction:column; gap:9px; padding:14px; min-height:0 }
        #list,main { overflow:auto; min-height:0; padding:4px }
        #list { margin:0 -4px }
        main { padding:18px clamp(14px,3vw,44px) 48px; background:var(--card) }
        main>div { max-width:1100px; margin:auto }
        section,details { padding:16px 0; border-top:1px solid var(--rule); margin-top:12px }
        details+details,section+section { margin-top:0 }
        summary { font-weight:600 }
        .node,.edge,.focus,article { display:block; padding:12px; border-radius:12px; background:var(--bg);
          border:1px solid var(--rule); width:100%; margin-bottom:8px }
        .node { display:flex; align-items:center; gap:10px; background:transparent; border-color:transparent; margin:0 }
        .node:hover { background:var(--card) }
        .node[aria-current],.focus { background:var(--tint); border-color:var(--blue) }
        .node strong { overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
        img { width:100%; max-height:172px; border-radius:6px; object-fit:contain; background:#101012 }
        .node img { width:50px; height:42px; flex:none }
        .flow { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; margin-top:14px }
        .focus { text-align:center; align-self:start; padding:18px 12px }
        .focus img,figure { margin:10px 0 }
        .edge { border-inline-start:3px solid var(--blue) }
        .sync { border-inline-start:3px dashed var(--sub) }
        .warning { color:var(--warning) } .error { color:var(--error) }
        article p,.edge span,dd { white-space:pre-wrap }
        dl { display:grid; grid-template-columns:minmax(90px,28%) 1fr; gap:5px 16px; margin-top:10px }
        dt,figcaption { color:var(--sub) } dd { margin:0; font:13px/1.5 ui-monospace,monospace }
        .pictures { display:flex; gap:14px } figure { flex:1; max-width:260px }
        dialog { background:var(--card); color:inherit; width:min(640px,95vw); max-height:85vh;
          border:1px solid var(--rule); border-radius:18px; padding:24px; box-shadow:0 12px 48px #0003 }
        dialog::backdrop { background:#15152266 }
        dialog h2 { flex:1 } dialog p { margin-top:9px }
        @media(max-width:980px) { .flow { grid-template-columns:1fr } .focus { grid-row:1 } }
        @media(max-width:720px) {
          body { height:auto } .workspace { display:block } #counts { flex-basis:100% }
          nav { border-right:0; border-bottom:1px solid var(--rule) } #list { max-height:30vh }
        }
        </style></head>
        <body>
        <header><h1 id="title">Martini · Frame Graph</h1><small id="counts"></small>
          <button id="info">Capture details</button><button id="compare" hidden>Comparison</button>
        </header>
        <dialog id="sheet" aria-labelledby="sheetTitle"><div class="row"><h2 id="sheetTitle"></h2><button id="close">Done</button></div>
          <div id="content"></div></dialog>
        <noscript>Enable JavaScript to explore this offline report.</noscript>
        <div class="workspace">
          <nav aria-label="Frame passes">
            <input id="search" type="search" placeholder="Search passes, resources, evidence" aria-label="Search passes">
            <div class="row"><select id="layers" aria-label="Layer"><option value="">All layers</option></select>
              <select id="order" aria-label="Pass view"><option value="all">Pass order</option>
                <option value="cost">GPU cost ↓</option><option value="issues">Warnings &amp; errors</option></select></div>
            <small id="matches" role="status"></small><div id="list"></div>
          </nav>
          <main><div class="row"><button id="back">‹ Back</button>
            <select id="edges" aria-label="Dependencies"><option value="">All links</option>
              <option value="data">Data flow</option><option value="sync">Synchronization</option></select>
          </div><div id="detail"></div></main>
        </div>
        <script id="records" type="application/x-ndjson">
        """#
    }

    private static func viewer(_ nonce: String) -> String {
        #"""
        </script><script nonce="\#(nonce)">
        'use strict';
        const byID = id => document.getElementById(id);
        const passes = [], nodes = new Map(), images = new Map(), incoming = new Map(), outgoing = new Map();
        let summary, capture, comparison;
        function connect(map, id, edge) {
          if (!map.has(id)) map.set(id, []);
          map.get(id).push(edge);
        }
        for (const line of byID('records').textContent.split('\n')) {
          if (!line) continue;
          const item = JSON.parse(line);
          switch (item.event) {
            case 'summary': summary = item; break;
            case 'capture': capture = item; break;
            case 'pass': nodes.set(item.id, item); passes.push(item); break;
            case 'endpoint': nodes.set(item.id, item); break;
            case 'link': connect(outgoing,item.from,item); connect(incoming,item.to,item); break;
            case 'comparison': comparison = item; break;
            case 'thumbnail': images.set(item.url,'data:image/png;base64,' + item.png); break;
          }
        }
        byID('records').remove();
        const changes = new Map(comparison?.differences.map(d => [d.id,d]));
        const title = p => p.name || p.label;
        const frameName = id => id < 0 ? 'Unassigned frame' : 'Frame '+id;
        const identity = p => `${p.layer} · #${p.id}`;
        const version = r => r.version == null ? '' : ` · v${r.version}`;
        const number = new Intl.NumberFormat(undefined,{maximumFractionDigits:3});
        const size = new Intl.NumberFormat(undefined,{maximumFractionDigits:2});
        function time(ns) {
          const n = Math.abs(ns);
          if (n >= 1e9) return number.format(ns/1e9)+' s';
          if (n >= 1e6) return number.format(ns/1e6)+' ms';
          if (n >= 1e3) return number.format(ns/1e3)+' µs';
          return ns+' ns';
        }
        function storage(bytes) {
          let n = Number(bytes);
          for (const unit of ['B','KiB','MiB','GiB','TiB','PiB','EiB']) {
            if (n < 1024) return size.format(n)+' '+unit;
            n /= 1024;
          }
          return bytes+' B';
        }
        function add(parent, tag, text, style) {
          const el = document.createElement(tag);
          if (text != null) el.textContent = text;
          if (style) el.className = style;
          parent.append(el);
          return el;
        }
        function properties(parent, fields) {
          const entries = Object.entries(fields).filter(([,v]) => v != null);
          if (!entries.length) return;
          const list = add(parent,'dl');
          for (const [k,v] of entries) {
            let key = k, value = v, exact;
            if (k.endsWith(' (ns)')) {
              key = k.slice(0,-5); value = time(v); exact = v+' ns';
            } else if (/^\d+$/.test(v)) {
              if (k.endsWith('_bytes') || ['length','row_pitch'].includes(k)) {
                value = storage(v); exact = v+' B';
              } else if (k === 'offset') value = v+' B';
              else if (k === 'width' || k === 'height') value = v+' px';
              else if (['draws','dispatches','pipeline_changes','image_run_draws','Cross-frame links'].includes(k)) value = number.format(v);
              else if (['duration_ns','cpu_ns','thread_cpu_ns','gpu_ns'].includes(k)) {
                key = k.slice(0,-3); value = time(v); exact = v+' ns';
              }
            }
            add(list,'dt',key);
            const item = add(list,'dd',value);
            if (exact) item.title = exact;
          }
        }
        function picture(parent, url, label) {
          if (!images.has(url)) return;
          const img = add(parent,'img');
          img.loading = 'lazy'; img.alt = label; img.src = images.get(url);
        }
        function preview(parent, url, label) {
          if (!url) return;
          const box = add(parent,'figure');
          picture(box,url,label);
          add(box,'figcaption',images.has(url) ? label : label+' · Preview unavailable');
        }
        function section(parent, heading) {
          const el = add(parent,'section');
          add(el,'h3',heading);
          return el;
        }
        function details(parent, heading) {
          const el = add(parent,'details');
          add(el,'summary',heading);
          return el;
        }
        const sheet = byID('sheet'), content = byID('content');
        function showSheet(label) {
          byID('sheetTitle').textContent = label;
          content.replaceChildren();
          sheet.showModal(); sheet.scrollTop = 0;
        }
        byID('close').onclick = () => sheet.close();
        document.title = byID('title').textContent = `Martini · ${frameName(summary.frame)}`;
        const totals = summary.findings;
        const count = (n,word,plural=word+'s') => `${number.format(n)} ${n === 1 ? word : plural}`;
        const duration = summary.timeline['Frame duration (ns)'];
        byID('counts').textContent = (duration == null ? '' : 'Frame duration '+time(duration)+' · ') +
          [count(summary.passes,'pass','passes'),count(totals.error,'error'),count(totals.warning,'warning')].join(' · ');
        byID('info').onclick = () => {
          showSheet('Capture details');
          add(content,'p',capture.url);
          for (const note of capture.notes) add(content,'p',note);
          preview(content,capture.finalImage,'Run output · not frame-specific');
          properties(content,capture.fields);
          const frame = section(content,frameName(summary.frame));
          preview(frame,capture.frame.image,'Composed frame output');
          if (duration != null) {
            const timeline = section(frame,'Selected frame timing');
            properties(timeline,{'Frame duration (ns)':duration,...summary.timeline});
            for (const note of summary.observations) add(timeline,'p',note);
            if (summary.overlappingWork) properties(details(timeline,'Including overlapping frames'),summary.overlappingWork);
          }
          properties(frame,{'Cross-frame links':summary.crossFrameLinks});
          properties(details(frame,'Recorded frame fields'),capture.frame.fields);
          const stages = Object.entries(capture.frame.stages);
          if (stages.length) properties(details(frame,'Recorded stage sums'),
            Object.fromEntries(stages.map(([k,v]) => [k.replaceAll('_',' ')+' (ns)',v])));
          properties(section(content,'Pass outcomes'),summary.outcomes);
          properties(section(content,'Links'),summary.links);
          properties(section(content,'Findings'),summary.findings);
        };
        if (comparison) {
          const button = byID('compare');
          button.hidden = false;
          button.textContent = `Comparison · ${number.format(summary.differences)}`;
          button.onclick = () => {
            showSheet('Comparison · Reference → Selected frame');
            for (const note of comparison.notes) add(content,'p',note);
            if (comparison.overlappingWork.length) {
              const overlap = details(content,'Including overlapping frames');
              for (const note of comparison.overlappingWork) add(overlap,'p',note);
            }
            for (const d of comparison.differences) {
              const item = add(content,d.id == null ? 'article' : 'button',null,'edge');
              add(item,'strong',d.label);
              add(item,'small',`Reference #${d.referenceID ?? '—'} → Candidate #${d.id ?? '—'}`);
              add(item,'span',d.changes.join('\n'));
              if (d.id != null) item.onclick = () => { sheet.close(); select(d.id); };
            }
          };
        }

        const detail = byID('detail'), edges = byID('edges'), back = byID('back');
        const trail = [], rows = new Map();
        let current;
        function neighbors(flow, links, input) {
          const col = add(flow,'div');
          const filtered = (links || []).filter(l => !edges.value || l.kind === edges.value);
          add(col,'h3',(input ? 'Incoming → ' : '→ Outgoing ')+number.format(filtered.length));
          if (!filtered.length) add(col,'small',edges.value ? 'No matching links' : 'No recorded links');
          for (const l of filtered) {
            const other = nodes.get(input ? l.from : l.to);
            const local = other.event === 'pass';
            const edge = add(col,local ? 'button' : 'article',null,'edge '+l.kind);
            if (local) edge.onclick = () => select(other.id);
            add(edge,'small',`${frameName(other.frame)} · ${identity(other)} · ${other.status}`);
            add(edge,'strong',title(other));
            add(edge,'small',(l.kind === 'sync' ? 'Sync' : 'Data')+(l.resource ? ' · '+l.resource : '')+version(l));
            add(edge,'span',l.evidence);
            if (!local) properties(edge,{'Original pass':other.originalID,Command:other.command,Path:other.tracePath});
          }
        }
        function graph(p) {
          const flow = add(detail,'div',null,'flow');
          neighbors(flow,incoming.get(p.id),true);
          const focus = add(flow,'div',null,'focus');
          add(focus,'small',identity(p)+' · '+p.kind);
          add(focus,'h2',title(p));
          picture(focus,p.preview,'Pass preview');
          add(focus,'strong',p.status);
          add(focus,'small',p.gpuNS == null ? 'GPU time unavailable' : time(p.gpuNS)+' · '+(p.source || 'Unknown source'));
          neighbors(flow,outgoing.get(p.id),false);
        }
        function inspect(p) {
          detail.replaceChildren();
          graph(p);
          if (p.related.length) {
            const related = add(section(detail,'Correlations'),'div',null,'row');
            for (const id of p.related) {
              const peer = nodes.get(id);
              const label = identity(peer)+' · '+title(peer);
              if (peer.event === 'pass') add(related,'button',label).onclick = () => select(id);
              else add(related,'span',`${frameName(peer.frame)} · ${label}`);
            }
          }
          for (const f of p.findings) {
            const box = add(detail,'article'), level = capture.severity[f.severity];
            add(box,'strong',level+' · '+f.kind,level);
            add(box,'p',f.message);
          }
          const diff = changes.get(p.id);
          if (diff) {
            const box = section(detail,diff.referenceID == null ? 'Unmatched' : 'Against reference #'+diff.referenceID);
            for (const line of diff.changes) add(box,'p',line);
          }
          const live = p.layer === 'Buffers' && summary.frameStartNS != null && p.gpuStart != null;
          properties(section(detail,'Evidence'),{'Original label':p.label,Command:p.command,Queue:p.queue,
            'Trace path':p.fields.trace_path,'GPU source':p.source,
            'GPU start in frame (ns)':live ? p.gpuStart-summary.frameStartNS : null,
            'GPU source time (ns)':live ? null : p.gpuStart,'GPU duration (ns)':p.gpuNS});
          if (Object.keys(p.pipeline).length) properties(section(detail,'Pipeline'),p.pipeline);
          if (p.operations.length) {
            const commands = section(detail,'Commands · '+number.format(p.operations.length));
            for (const command of p.operations) properties(details(commands,command.trace_path || command.kind),command);
          }
          if (p.accesses.length) {
            const resources = section(detail,'Resource accesses · '+number.format(p.accesses.length));
            for (const a of p.accesses) {
              const card = add(resources,'article');
              add(card,'strong',`${a.mode} · ${a.resource}${version(a)}`);
              add(card,'small','Allocation · '+a.allocation);
              if (a.resolution) add(card,'p',a.resolution);
              const pictures = add(card,'div',null,'pictures');
              preview(pictures,a.before,'Before'); preview(pictures,a.after,'After');
              properties(card,a.fields);
            }
          }
          if (Object.keys(p.fields).length) properties(details(detail,'Recorded fields'),p.fields);
        }
        function select(id,remember=true) {
          const navigating = current != null;
          if (navigating) {
            if (remember && current !== id) trail.push(current);
            rows.get(current).removeAttribute('aria-current');
          }
          current = id;
          back.disabled = !trail.length;
          const row = rows.get(id);
          row.setAttribute('aria-current','true');
          if (navigating && row.isConnected) row.scrollIntoView({block:'nearest'});
          inspect(nodes.get(id));
          detail.parentElement.scrollTop = 0;
          if (navigating && matchMedia('(max-width:720px)').matches) detail.parentElement.scrollIntoView();
        }
        back.onclick = () => select(trail.pop(),false);
        edges.onchange = () => inspect(nodes.get(current));
        const search = byID('search'), layers = byID('layers'), order = byID('order'), list = byID('list');
        for (const [layer,count] of Object.entries(summary.layers)) layers.add(new Option(`${layer} · ${number.format(count)}`,layer));
        const index = new Map();
        for (const p of passes) {
          const levels = p.findings.map(f => capture.severity[f.severity]);
          index.set(p.id,JSON.stringify([identity(p),p,levels,incoming.get(p.id),outgoing.get(p.id),changes.get(p.id)]).toLowerCase());
          const row = document.createElement('button');
          rows.set(p.id,row);
          row.className = 'node'; row.onclick = () => select(p.id);
          picture(row,p.preview,'');
          const text = add(row,'span');
          add(text,'strong',title(p));
          add(text,'small',`${identity(p)} · ${p.status}`+(p.gpuNS == null ? '' : ' · '+time(p.gpuNS)));
          const severity = p.findings.reduce((highest,f) => Math.max(highest,f.severity),-1);
          if (severity >= 0) {
            const level = capture.severity[severity];
            add(text,'small',count(p.findings.length,'finding')+' · '+level,level);
          }
        }
        function filter() {
          const terms = search.value.toLowerCase().trim().split(/\s+/);
          const matches = passes.filter(p => (!layers.value || layers.value === p.layer) &&
            (order.value !== 'issues' || p.findings.some(f => f.severity > 0)) &&
            terms.every(t => index.get(p.id).includes(t)));
          if (order.value === 'cost') matches.sort((a,b) => (b.gpuNS ?? -1) - (a.gpuNS ?? -1));
          byID('matches').textContent = `${number.format(matches.length)} of ${count(passes.length,'pass','passes')}`;
          const group = document.createDocumentFragment();
          for (const p of matches) group.append(rows.get(p.id));
          list.replaceChildren(group);
          list.scrollTop = 0;
        }
        search.oninput = layers.onchange = order.onchange = filter;
        search.onkeydown = e => { if (e.key === 'Enter') list.firstElementChild?.click(); };
        filter();
        if (passes.length) select(passes[0].id,false);
        else {
          back.disabled = edges.disabled = true;
          add(detail,'p','No passes were recorded for this frame.');
        }
        </script></body></html>
        """#
    }
}
