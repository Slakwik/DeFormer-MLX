import SwiftUI
import AppKit
import UniformTypeIdentifiers
import AVFoundation

let keys = ["drums","bass","vocals","piano","ac_guitar","e_guitar","wind","pitched_perc","keys","sitar","sfx","strings"]
let labels = ["Ударные","Бас","Вокал","Фортепиано","Акустическая гитара","Электрогитара","Духовые","Тональная перкуссия","Клавишные","Ситар","Эффекты","Струнные"]
let mint = Color(red:0.31,green:0.89,blue:0.76)
let fm = FileManager.default
final class Job: ObservableObject {
    @Published var file: URL?
    @Published var folder = fm.urls(for:.musicDirectory,in:.userDomainMask)[0]
    @Published var selected = Set(keys)
    @Published var model = "s"
    @Published var mode = "balanced"
    @Published var overlap = "25"
    @Published var paused = false
    @Published var metrics = ""
    var pauseFlag: URL?
    func togglePause() {
        guard let flag = pauseFlag, busy else {return}
        do {
            if paused {try fm.removeItem(at:flag)} else {try Data().write(to:flag)}
            paused.toggle()
        } catch { self.error = error.localizedDescription }
    }
    @Published var busy = false
    @Published var hover = false
    @Published var status = "Выберите аудиофайл"
    @Published var fraction = 0.0
    @Published var result: URL?
    @Published var error = ""
    var task: Process?
    var cancelled = false
    var player: AVAudioPlayer?
    func choose(_ dir: Bool = false) {
        let p = NSOpenPanel()
        p.canChooseDirectories = dir
        p.canChooseFiles = !dir
        p.allowedContentTypes = dir ? [.folder] : [.audio]
        p.canCreateDirectories = dir
        if p.runModal() == .OK, let url = p.url {
            if dir { folder = url } else { load(url) }
        }
    }
    func load(_ url: URL) {
        guard !busy else {return}
        player?.stop()
        result = nil
        file = url
        status = "Готово к разделению"
    }
    func cancel() {
        cancelled = true
        status = "Отмена…"
        if task?.isRunning == true { task?.terminate() }
    }
    func start() {
        guard let file, !busy, !selected.isEmpty, let r = Bundle.main.resourceURL else {return}
        player?.stop()
        let temp = folder.appendingPathComponent(".deformer-"+UUID().uuidString)
        let base = folder.appendingPathComponent(file.deletingPathExtension().lastPathComponent+" — DeFormer")
        let p = Process(), pipe = Pipe()
        p.executableURL = r.appendingPathComponent("runtime/bin/python3.12")
        p.arguments = ["-IBu",r.appendingPathComponent("core/engine.py").path,file.path,temp.path,model,mode,overlap,keys.filter{selected.contains($0)}.joined(separator:",")]
        p.environment = ["PATH":"/usr/bin:/bin","HOME":fm.homeDirectoryForCurrentUser.path,"LANG":"en_US.UTF-8"]
        p.standardOutput = pipe
        p.standardError = pipe
        do {
            try fm.createDirectory(at: temp, withIntermediateDirectories:true)
            try p.run()
        } catch {
            try? fm.removeItem(at:temp)
            self.error = error.localizedDescription
            return
        }
        task = p
        metrics = ""
        paused = false
        pauseFlag = temp.appendingPathComponent(".pause")
        result = nil
        busy = true
        cancelled = false
        fraction = 0
        status = "Запуск…"
        DispatchQueue.global(qos:.userInitiated).async {
            var log = "", pending = ""
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty {break}
                let msg = String(decoding:data,as:UTF8.self)
                log = String((log + msg).suffix(2000))
                pending += msg
                var lines = pending.components(separatedBy:"\n")
                pending = lines.removeLast()
                for line in lines where !line.isEmpty {
                    DispatchQueue.main.async {
                        guard !self.cancelled else {return}
                        let parts = line.dropFirst().split(separator:"/")
                        if line.hasPrefix("@"),parts.count == 4,let a = Double(parts[0]),let b = Double(parts[1]) {
                            self.fraction = a/b
                            let secs = Int(parts[2]) ?? -1
                            let eta = secs < 0 ? "Расчёт времени…" : String(format:"Осталось ≈ %d:%02d",secs/60,secs%60)
                            self.metrics = eta + "   ·   Пик MLX " + parts[3] + " ГБ"
                            self.status = a == b ? "Сохранение…" : "Разделение · \(Int(100*a/b)) %"
                        } else if line.hasPrefix("Подготовка") || line.hasPrefix("Загрузка") {self.status = line}
                    }
                }
            }
            p.waitUntilExit()
            let detail = String(log.suffix(700))
            DispatchQueue.main.async {
                defer { self.busy = false; self.paused = false; self.task = nil; try? fm.removeItem(at:temp) }
                if self.cancelled { self.status = "Отменено"; return }
                guard p.terminationStatus == 0 else {
                    self.status = "Ошибка обработки"
                    self.error = detail.isEmpty ? "Не удалось завершить обработку. Попробуйте Эко." : detail
                    return
                }
                var dest = base, i = 2
                while fm.fileExists(atPath:dest.path) { dest = URL(fileURLWithPath:base.path+" (\(i))"); i += 1 }
                do {
                    try fm.moveItem(at:temp,to:dest)
                    self.result = dest
                    self.status = "Дорожки сохранены"
                } catch { self.error = error.localizedDescription; self.status = "Ошибка сохранения" }
            }
        }
    }
}
struct Studio: View {
    @StateObject var job = Job()
    var source: some View {
        Button {job.choose()} label: {
            HStack(spacing:16) {
                Image(systemName:job.file == nil ? "square.and.arrow.down" : "waveform").font(.system(size:30)).foregroundStyle(mint)
                VStack(alignment:.leading,spacing:5) {
                    Text(job.file?.lastPathComponent ?? "Перетащите аудио сюда").font(.headline).lineLimit(1).truncationMode(.middle)
                    Text(job.file == nil ? "WAV, MP3, M4A, AIFF, FLAC" : "Нажмите, чтобы сменить файл").foregroundStyle(.secondary)
                }
                Spacer()
                Text("Выбрать…").foregroundStyle(mint)
            }.padding(20).background(mint.opacity(job.hover ? 0.18:0.055),in:RoundedRectangle(cornerRadius:14))
            .overlay(RoundedRectangle(cornerRadius:14).strokeBorder(mint.opacity(job.hover ? 1:0.45),style:StrokeStyle(lineWidth:1,dash:[6,5])))
        }.buttonStyle(.plain)
        .dropDestination(for:URL.self) {urls,_ in
            guard let url = urls.first, url.isFileURL, !job.busy else {return false}
            job.load(url); return true
        } isTargeted: {job.hover = $0}
    }
    var stems: some View {
        VStack(spacing:12) {
            HStack {
                Text("Дорожки").font(.headline)
                Text("\(job.selected.count) из 12").foregroundStyle(.secondary)
                Spacer()
                Button(job.selected.count == 12 ? "Снять выбор" : "Выбрать все") {
                    job.selected = job.selected.count == 12 ? [] : Set(keys)
                }.buttonStyle(.plain).foregroundStyle(mint)
            }
            LazyVGrid(columns:Array(repeating:GridItem(.flexible(),spacing:9),count:3),spacing:9) {
                ForEach(keys.indices,id:\.self) { i in
                    let key = keys[i], on = job.selected.contains(key)
                    HStack(spacing:6) {
                        Button {
                            if on {job.selected.remove(key)} else {job.selected.insert(key)}
                        } label:{
                            HStack {
                                Image(systemName:on ? "checkmark.circle.fill":"circle").foregroundStyle(on ? mint:Color.secondary)
                                Text(labels[i]).lineLimit(1).minimumScaleFactor(0.8)
                                Spacer(minLength:0)
                            }.contentShape(Rectangle())
                        }.buttonStyle(.plain)
                        if let url = job.result?.appendingPathComponent(key+".wav"), fm.fileExists(atPath:url.path) {
                            Button {
                                job.player?.stop()
                                do {job.player = try AVAudioPlayer(contentsOf:url); job.player?.play()}
                                catch {job.error = error.localizedDescription}
                            } label:{Image(systemName:"play.fill")}.buttonStyle(.plain).help("Прослушать экспорт")
                        }
                    }.padding(.horizontal,11).frame(height:38).background(.white.opacity(on ? 0.075:0.03),in:RoundedRectangle(cornerRadius:9))
                }
            }
        }
    }
    var body: some View {
        VStack(alignment:.leading,spacing:20) {
            HStack {
                Image(systemName:"waveform").font(.title).foregroundStyle(mint)
                Text("DeFormer MLX").font(.system(size:25,weight:.bold))
                Spacer()
                Text("WAV  ·  44,1 кГц  ·  32-bit float").foregroundStyle(.secondary)
            }
            Group {
                source
                HStack(spacing:18) {
                    Picker("Модель",selection:$job.model) {
                        Text("S · быстрее").tag("s")
                        Text("M · точнее").tag("m")
                    }.pickerStyle(.segmented)
                    Picker("Режим",selection:$job.mode) {
                        Text("Эко").tag("eco")
                        Text("Баланс").tag("balanced")
                        Text("Максимум").tag("max")
                    }.pickerStyle(.segmented).frame(width:345)
                }
                HStack {
                    Text(job.mode == "eco" ? "Малые блоки и паузы для снижения нагрузки" : job.mode == "max" ? "Крупные блоки без пауз, больше расход памяти" : "Средние блоки с короткими паузами")
                        .foregroundStyle(.secondary).font(.callout)
                    Spacer()
                    Picker("Перекрытие",selection:$job.overlap) {
                        Text("25 %").tag("25")
                        Text("50 %").tag("50")
                    }.pickerStyle(.segmented).frame(width:220)
                    .help("25 % — меньше вычислений. 50 % — исходная настройка DeFormer для более плавных стыков.")
                }
                stems
                HStack {
                    Image(systemName:"folder").foregroundStyle(mint)
                    Text(job.folder.path(percentEncoded:false)).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                    Spacer()
                    Button("Сменить папку…"){job.choose(true)}
                }
            }.disabled(job.busy)
            Divider()
            HStack {
                VStack(alignment:.leading,spacing:6) {
                    Text(job.paused ? "Пауза" : job.status).fontWeight(.medium)
                    if job.busy {
                        ProgressView(value:job.fraction).frame(width:310)
                        Text(job.metrics).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                    }
                    else {Text("Локальная обработка  ·  CC BY-NC 4.0").font(.caption).foregroundStyle(.secondary)}
                }
                Spacer()
                if job.busy {
                    Button(job.paused ? "Продолжить" : "Пауза"){job.togglePause()}.controlSize(.large)
                    Button("Отменить"){job.cancel()}.controlSize(.large) }
                else {
                    if let dest = job.result {
                        Button {job.player?.stop()} label:{Image(systemName:"stop.fill")}.help("Остановить")
                        Button("В Finder"){NSWorkspace.shared.open(dest)}
                    }
                    Button("Разделить"){job.start()}.controlSize(.large).buttonStyle(.borderedProminent).tint(.teal)
                        .keyboardShortcut(.defaultAction).disabled(job.file == nil || job.selected.isEmpty)
                }
            }.frame(height:59)
        }.padding(26).frame(width:740).background(Color(red:0.085,green:0.10,blue:0.135))
        .preferredColorScheme(.dark)
        .alert("DeFormer",isPresented:Binding(get:{!job.error.isEmpty},set:{if !$0 { job.error = "" }})) {Button("Закрыть") {job.error = ""}} message:{Text(job.error)}
        .onReceive(NotificationCenter.default.publisher(for:NSApplication.willTerminateNotification)){_ in job.cancel()}
    }
}
@main struct DeFormerApp: App {
    var body: some Scene {
        Window("DeFormer MLX",id:"studio") {Studio()}.windowResizability(.contentSize).windowStyle(.hiddenTitleBar)
    }
}
