#include "scenario/control.h"
#include "scenario/director.h"
#include "scenario/plan.h"
#include "scenario/recorder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <ios>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace martini::scene {
namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

constexpr std::string_view shootout = R"(runs 1
compare 1
streams 2
scene shootout            # comments and blank lines are fine

place 100 -200 5
camera 0 -10 3 look 0 0 1 fov 60
time 23:30
weather am_heavyrain
density 0 0.5
settle 2
measure 6
at 2 fight police thieves
at 0 ped police s_m_x_pg_policeambient_00 0 0 0 count 6 arm lo_police_officer
at 0 ped thieves a_m_y_skater_01 0 20 0 heading 180 count 2
at 0 vehicle ambulance 5 5 0
at 4 explode grenade 0 10 0
)";

Session parsed(std::string_view text) {
    Session session;
    const auto why = parse(text, session);
    require(why.empty(), why.c_str());
    return session;
}

void names() {
    // Published values: the player's model key, a police model's, and two joaat hashes.
    require(model_key("player_story000_00") == 0x6b13b6b43f959856, "model key");
    require(model_key("S_M_X_PG_PoliceAmbient_00") == 0x9a48388b0ad1e29f, "model key case");
    require(model_key("aphid") == 0x64c00b97dcd65192, "short model key");
    require(model_key("0x6B13B6B43F959856") == 0x6b13b6b43f959856, "literal model key");
    require(name_hash("THUNDER") == 0xb677829f, "weather hash");
    require(name_hash("lo_police_officer") == 0xadbc0c67, "loadout hash");
}

void plans() {
    const auto session = parsed(shootout);
    const auto& scene = session.scenes.at(0);
    require(scene.events.size() == 5 && scene.hour == 23 && scene.minute == 30, "scene fields");
    require(session.total_runs() == 2 && session.arm(0) == 0 && session.arm(1) == 1, "arms");
    Session four;
    four.compare = true;
    require(four.arm(2) == 1 && four.arm(3) == 0, "ABBA order");

    constexpr std::array bad{
        "",
        "scene a\nplace 1 2\n",
        "scene a\nplace 1 2 nan\n",
        "scene a\ntime 24:00\n",
        "scene a\nat 0 ped g m 0 0 0 count\n",
        "scene a\nat 0 ped g m 0 0 0 count 0\n",
        "scene a\nat 0 vehicle m 0 0 0 arm x\n",
        "scene a\nat 1 fight a b\n",
        "scene a\nat 99 explode grenade 0 0 0\n",
        "scene a\nat 1 explode nuke 0 0 0\n",
        "scene a\nat 0 ped g m 0 0 0 count 60\nat 0 ped h m 0 0 0 count 60\n",
        "runs 0\nscene a\n",
        "wobble 1\nscene a\n",
    };
    for (const auto* text : bad) {
        Session ignored;
        require(!parse(text, ignored).empty(), text);
    }
}

// The title as it answers when all goes well. Creation takes three polls.
class Double final : public Title {
public:
    struct Call {
        std::string name;
        std::vector<std::uint64_t> cells;
    };
    std::vector<Call> calls;
    std::vector<SceneControl> controls;
    std::map<int, int> polls;
    int tickets = 0;
    bool playable = true;
    bool refuse = false;

    Result call(const Native& function, const Cells& cells) override {
        const std::string name = function.name;
        calls.push_back({name, {cells.data(), cells.data() + cells.size()}});
        if (name == native::player.name) {
            return {playable ? 7U : 0U, 0, 0, 0};
        }
        return {name == native::switching.name ? 0U : 1U, 0, 0, 0};
    }
    int begin(const Native& create, const Cells& cells) override {
        call(create, cells);
        require(cells.size() == 13, "the type token must be the fourteenth cell");
        return ++tickets;
    }
    Spawn poll(int ticket, Entity& entity) override {
        if (++polls[ticket] < 3) {
            return Spawn::Pending;
        }
        entity = {static_cast<std::uint64_t>(1000 + ticket), 1};
        return refuse ? Spawn::Failed : Spawn::Ready;
    }
    void publish(const SceneControl& control) override {
        require(control.check == scene_check(&control), "control check");
        controls.push_back(control);
    }
    void log(const std::string& line) override {
        lines.push_back(line);
    }

    [[nodiscard]] std::size_t count(const Native& function) const {
        return static_cast<std::size_t>(std::ranges::count(calls, function.name, &Call::name));
    }
    std::vector<std::string> lines;
};

void play(Director& director) {
    for (int frame = 0; frame < 400 * 30 && !director.finished(); ++frame) {
        director.tick(frame / 30.0);
    }
    require(director.finished(), "the session must end");
}

void whole_session() {
    Double title;
    Director director(title, parsed(shootout));
    play(director);

    std::vector<std::pair<unsigned, unsigned>> seen;
    for (const auto& control : title.controls) {
        seen.emplace_back(control.stage, control.arm);
        require(control.failed == 0, "nothing may fail");
        require((control.streams == 2) == (control.stage == SceneShot),
                "streams are saved outside the measurement");
    }
    const std::vector<std::pair<unsigned, unsigned>> expected{{SceneBoot, 0},
                                                              {SceneSetup, 0},
                                                              {SceneSettle, 0},
                                                              {SceneMeasure, 0},
                                                              {SceneShot, 0},
                                                              {SceneCleanup, 0},
                                                              {SceneSetup, 1},
                                                              {SceneSettle, 1},
                                                              {SceneMeasure, 1},
                                                              {SceneShot, 1},
                                                              {SceneDone, 1}};
    require(seen == expected, "stage order");
    require(title.count(native::create_ped) == 16 && title.count(native::create_vehicle) == 2,
            "everyone is made in both runs");
    require(title.count(native::remove) == 18, "everyone is removed again");
    require(title.count(native::combat) == 16 && title.count(native::explode) == 2, "events");
    require(title.count(native::loadout) == 12, "only the armed group gets weapons");
}

void cells_match_the_title() {
    Double title;
    Director director(title, parsed(shootout));
    play(director);
    const auto first = [&](const Native& function) {
        return std::ranges::find(title.calls, function.name, &Double::Call::name)->cells;
    };
    const auto ped = first(native::create_ped);
    require(ped[0] == model_key("s_m_x_pg_policeambient_00"), "model");
    require(ped[1] == 0xc3480000'42c80000 && ped[2] == 0x40a00000, "packed position 100,-200,5");
    require(ped[4] == 1 && ped[5] == 0 && ped[6] == 1 &&
                ped[9] == static_cast<std::uint32_t>(-15793149),
            "ped flags");
    const auto vehicle = first(native::create_vehicle);
    require(vehicle[3] == 0xffffffff'00000000 && vehicle[7] == 0x10100 &&
                vehicle[10] == 0xbf800000'00000000,
            "vehicle block");
    require(first(native::combat).size() == 8 && first(native::set_coords).size() == 9 &&
                first(native::weather).size() == 7 && first(native::explode).size() == 7 &&
                first(native::camera).size() == 8,
            "cell counts");
}

void trouble() {
    Double refusing;
    refusing.refuse = true;
    Director refused(refusing, parsed(shootout));
    play(refused);
    require(std::ranges::any_of(refusing.controls,
                                [](const SceneControl& c) {
                                    return c.stage == SceneMeasure && c.failed == 1;
                                }),
            "a run with missing people must be marked");

    Double stuck;
    stuck.playable = false;
    Director director(stuck, parsed(shootout));
    play(director);
    require(stuck.controls.back().stage == SceneAborted, "no world: give up");
}

SceneControl control(std::uint64_t sequence, SceneStage stage) {
    SceneControl result{};
    result.magic = SCENE_MAGIC;
    result.sequence = sequence;
    result.scene = 3;
    result.run = 1;
    result.stage = stage;
    return result;
}

void write_control(const std::string& folder, SceneControl control) {
    control.check = scene_check(&control);
    std::ofstream(folder + "/control", std::ios::binary)
        .write(reinterpret_cast<const char*>(&control), sizeof(control));
}

std::string contents(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

// Runs in a folder the Make target made. Follows the control file through one run.
void recorder(const std::string& folder) {
    require(scene_arm() == -1, "no arm before the first control");
    const std::array<std::uint64_t, 7> words{0x10001, 0x6000e, 0, 0, 0, 0, 0};
    auto measured = control(1, SceneMeasure);
    measured.arm = 1;
    write_control(folder, measured);
    scene_presented(1, 100);
    require(scene_arm() == 1 && !scene_wants_picture() && !scene_wants_stream(), "arm");
    scene_submitted(words.data(), words.size());
    scene_presented(2, 350);
    auto shot = control(2, SceneShot);
    shot.streams = 1;
    write_control(folder, shot);
    scene_presented(3, 50); // WinMac reset its total: count from zero.
    require(scene_wants_picture() && scene_wants_stream(), "shot stage");

    const SceneTexture texture{};
    scene_stream(words.data(), words.size(), &texture, 1);
    const std::array<std::uint8_t, 8> pixels{1, 2, 3, 4, 5, 6, 7, 8};
    scene_picture(pixels.data(), 1, 2, 4);
    require(!scene_wants_picture(), "one picture a run");
    scene_presented(4, 60);
    require(!scene_wants_stream(), "only the frames asked for");
    auto torn = control(3, SceneDone); // Its check does not match.
    torn.arm = 1;
    std::ofstream(folder + "/control", std::ios::binary)
        .write(reinterpret_cast<const char*>(&torn), sizeof(torn));
    scene_presented(5, 70);
    require(scene_arm() == 0, "a torn control must be ignored");
    write_control(folder, control(4, SceneDone));
    scene_presented(6, 80);

    const auto frames = contents(folder + "/frames.csv");
    for (const auto* row : {"\n3,1,1,3,0,1,2,", ",250,1,1,0\n", ",50,0,0,0\n"}) {
        require(frames.find(row) != std::string::npos, "frame rows");
    }
    require(contents(folder + "/picture-3-1.bgra").size() == 16, "picture");
    require(contents(folder + "/stream-3-1.mmstream").size() ==
                sizeof(SceneSubmission) + sizeof(SceneTexture) + sizeof(words),
            "stream");
}

void texture_handles() {
    std::vector<std::uint64_t> words(53 + 16, 0);
    words[0] = 53U << 16U | 5U;
    words[1] = 11;
    words[6] = 12;
    words[41] = 13;
    words[45] = 13; // The same depth/stencil texture twice.
    words[53] = 16U << 16U | 28U;
    words[54] = 11;
    words[59] = 14;
    std::array<std::uint64_t, 8> handles{};
    const auto found = scene_textures(words.data(), words.size(), handles.data(), handles.size());
    require(found == 4 && handles[0] == 11 && handles[1] == 12 && handles[2] == 13 &&
                handles[3] == 14,
            "each texture once");
    require(scene_textures(words.data(), words.size(), handles.data(), 2) >= 4, "short of room");
    require(scene_textures(words.data(), 20, handles.data(), 8) == 0, "truncated packet");
}

} // namespace
} // namespace martini::scene

int main(int argc, char** argv) try {
    using namespace martini::scene;
    names();
    plans();
    whole_session();
    cells_match_the_title();
    trouble();
    texture_handles();
    for (int i = 1; i < argc; ++i) { // Scene files must stay valid.
        Session session;
        const auto why = parse(contents(argv[i]), session);
        require(why.empty(), (std::string(argv[i]) + ": " + why).c_str());
    }
    if (const char* folder = std::getenv("MARTINI_SCENE_DIR")) {
        recorder(folder);
    }
    std::puts("PASS: scenario");
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return EXIT_FAILURE;
}
