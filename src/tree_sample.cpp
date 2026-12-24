#include "tree_sample.h"
#include "datagen.h"
#include "movegen.h"
#include "pgn.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_set>
#include <vector>

void chessboard_record(const Position& pos, std::int16_t score, unsigned char result, unsigned char out[32]) {
    std::memset(out, 0, 32);
    const bool black = pos.side_to_move() == Color::Black;
    std::array<int, 64> rel{};  // by square of the side to move's view: the nibble + 1 (0 empty)
    int ksq = 0, opp_ksq = 0;
    for (int s = 0; s < 64; ++s) {
        const Piece p = pos.piece_at(s);
        if (p == NO_PIECE) continue;
        const int t = black ? s ^ 56 : s;
        const bool theirs = (p >= BP) != black;  // the side not to move's
        const int type = type_of(p);
        rel[static_cast<std::size_t>(t)] = ((theirs ? 8 : 0) | type) + 1;
        if (type == 5) (theirs ? opp_ksq : ksq) = t;
    }
    std::uint64_t occ = 0;
    int idx = 0;
    for (int t = 0; t < 64; ++t) {
        if (!rel[static_cast<std::size_t>(t)]) continue;
        occ |= std::uint64_t{1} << t;
        out[8 + idx / 2] |= static_cast<unsigned char>((rel[static_cast<std::size_t>(t)] - 1) << (4 * (idx & 1)));
        ++idx;
    }
    std::memcpy(out, &occ, 8);  // little-endian, as bullet reads it
    std::memcpy(out + 24, &score, 2);
    out[26] = result;
    out[27] = static_cast<unsigned char>(ksq);
    out[28] = static_cast<unsigned char>(opp_ksq ^ 56);
}

void tree_board_record(const Position& pos, unsigned char out[32]) {
    chessboard_record(pos, 0, 1, out);
    out[29] = static_cast<unsigned char>((pos.castling_rights() & 15) | (pos.side_to_move() == Color::Black ? 0x80 : 0));
    out[30] = static_cast<unsigned char>(pos.ep_square() + 1);
    out[31] = static_cast<unsigned char>(std::min(pos.halfmove_clock(), 255));
}

bool tree_board_fen(const unsigned char b[32], int fullmove, std::string& fen) {
    static constexpr char CHARS[] = "PNBRQKpnbrqk";
    std::uint64_t occ;
    std::memcpy(&occ, b, 8);
    if (std::popcount(occ) > 32) return false;
    const bool black = b[29] & 0x80;
    std::array<int, 64> board;
    board.fill(-1);
    int idx = 0;
    for (std::uint64_t o = occ; o; o &= o - 1, ++idx) {
        const int t = std::countr_zero(o);
        const int nib = (b[8 + idx / 2] >> (4 * (idx & 1))) & 15;
        const int type = nib & 7;
        if (type > 5) return false;
        const bool white = ((nib & 8) != 0) == black;  // the side not to move's when "theirs"
        board[static_cast<std::size_t>(black ? t ^ 56 : t)] = (white ? WP : BP) + type;
    }
    std::string f;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const int p = board[static_cast<std::size_t>(r * 8 + file)];
            if (p < 0) {
                ++empty;
                continue;
            }
            if (empty) f += static_cast<char>('0' + empty);
            empty = 0;
            f += CHARS[p];
        }
        if (empty) f += static_cast<char>('0' + empty);
        if (r) f += '/';
    }
    f += black ? " b " : " w ";
    const int c = b[29] & 15;
    if (!c) f += '-';
    if (c & Position::WK_CASTLE) f += 'K';
    if (c & Position::WQ_CASTLE) f += 'Q';
    if (c & Position::BK_CASTLE) f += 'k';
    if (c & Position::BQ_CASTLE) f += 'q';
    f += ' ';
    if (b[30] == 0 || b[30] > 64) {
        f += '-';
    } else {
        f += static_cast<char>('a' + (b[30] - 1) % 8);
        f += static_cast<char>('1' + (b[30] - 1) / 8);
    }
    f += ' ' + std::to_string(b[31]) + ' ' + std::to_string(std::max(fullmove, 1));
    fen = f;
    return true;
}

void TreeSampler::write(const Position& pos, char kind, int depth, int ply, int eval) {
    if (binary_) {
        unsigned char r[32];
        chessboard_record(pos, 0, 1, r);
        out_.write(reinterpret_cast<const char*>(r), 32);
    } else {
        out_ << kind << ';' << depth << ';' << ply << ';' << eval << ';' << pos.fen() << '\n';
    }
    ++written_;
}

namespace {
// A position field: a FEN, or "startpos moves <uci...>" (tools/research/collapse.py's positions).
bool read_position(const std::string& field, Position& pos, std::vector<std::uint64_t>& history) {
    history.clear();
    if (field.rfind("startpos", 0) != 0) return pos.set_fen(field);
    pos.set_startpos();
    std::istringstream ss(field);
    std::string token;
    ss >> token;  // startpos
    if (!(ss >> token)) return true;
    if (token != "moves") return false;
    while (ss >> token) {
        MoveList moves;
        int count = 0;
        generate_legal(pos, moves, count);
        bool found = false;
        for (int i = 0; i < count && !found; ++i) {
            if (pos.move_to_uci(moves[i]) == token) {
                history.push_back(pos.key());
                StateInfo st;
                pos.make_move(moves[i], st);
                found = true;
            }
        }
        if (!found) return false;
    }
    return true;
}

// A line's position: the text before a '|' (the trainer's text, datatext's), or the last ';' field (treesample's
// and evalfens' lines), or the whole line.
std::string position_field(const std::string& line) {
    std::string f;
    if (const auto bar = line.find('|'); bar != std::string::npos) f = line.substr(0, bar);
    else if (const auto cut = line.rfind(';'); cut != std::string::npos) f = line.substr(cut + 1);
    else f = line;
    while (!f.empty() && (f.back() == ' ' || f.back() == '\r')) f.pop_back();
    return f;
}

// One root searched with the sampler on: its own line first.
std::uint64_t sample_root(Searcher& searcher, TreeSampler& sampler, Position& pos,
                          const std::vector<std::uint64_t>& history, std::uint64_t nodes) {
    searcher.new_game();
    const Searcher::RootEval root = searcher.root_eval(pos);
    sampler.write(pos, 'g', 0, 0, root.static_eval - root.correction);
    searcher.set_tree_sample(&sampler);
    SearchLimits limits;
    limits.nodes = nodes;
    searcher.search(pos, limits, history, false);
    searcher.set_tree_sample(nullptr);
    sampler.end_search();
    return searcher.nodes();
}
}  // namespace

void tree_sample(Searcher& searcher, const TreeSampleOptions& o, std::ostream& log) {
    if (!CONT_LOG_BUILD) {
        log << "info string treesample needs a build configured with -DCONT_LOG=ON" << std::endl;
        return;
    }
    std::ifstream file(o.fens.empty() ? o.in : o.fens);
    std::ofstream out(o.out, o.binary ? std::ios::out | std::ios::binary : std::ios::out);
    if (!file || !out) {
        log << "info string treesample: cannot read " << (o.fens.empty() ? o.in : o.fens) << " or write " << o.out
            << std::endl;
        return;
    }
    TreeSampler sampler(out, o.rate, o.seed, o.anchor_depth, o.anchor_max, o.binary);
    int done = 0, unreadable = 0;
    std::uint64_t nodes = 0;
    // Each root's budget: o.nodes, or (nodes_min) log-uniform from nodes_min to o.nodes.
    std::mt19937_64 budget_rng(o.seed ^ 0x5bd1e995ULL);
    const auto budget = [&]() -> std::uint64_t {
        if (o.nodes_min == 0 || o.nodes_min >= o.nodes) return o.nodes;
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(budget_rng);
        const double lo = std::log(static_cast<double>(o.nodes_min)), hi = std::log(static_cast<double>(o.nodes));
        return static_cast<std::uint64_t>(std::exp(lo + u * (hi - lo)));
    };
    if (!o.fens.empty()) {
        // Root positions in order (the caller samples them, e.g. from an export's text).
        std::string line;
        while (done < o.positions && std::getline(file, line)) {
            Position pos;
            std::vector<std::uint64_t> history;
            if (!read_position(position_field(line), pos, history)) {
                ++unreadable;
                continue;
            }
            if (pos.in_check(pos.side_to_move())) continue;  // no static evaluation at the root
            nodes += sample_root(searcher, sampler, pos, history, budget());
            ++done;
        }
        log << "info string treesample: " << done << " root positions (" << unreadable << " unreadable), " << nodes
            << " nodes, " << sampler.written() << " lines (" << sampler.anchors() << " anchors) written to " << o.out << std::endl;
        return;
    }
    const std::vector<pgn::Game> games = pgn::read(file);
    if (games.empty()) {
        log << "info string treesample: no games in " << o.in << std::endl;
        return;
    }
    std::mt19937_64 rng(o.seed);
    for (int tries = 0; done < o.positions && tries < 20 * o.positions; ++tries) {
        const pgn::Game& game = games[rng() % games.size()];
        const int plies = static_cast<int>(game.moves.size());
        if (plies <= o.min_ply) continue;
        const int ply = o.min_ply + static_cast<int>(rng() % static_cast<std::uint64_t>(plies - o.min_ply));
        Position pos;
        if (!pos.set_fen(game.fen)) {
            ++unreadable;
            continue;
        }
        // Replay to the sampled ply, keeping the keys for repetitions (as game_telemetry).
        std::vector<std::uint64_t> history;
        bool ok = true;
        for (int i = 0; i < ply && ok; ++i) {
            const Move m = pgn::parse_san(pos, game.moves[static_cast<std::size_t>(i)]);
            if (m == Move{}) {
                ok = false;
                break;
            }
            history.push_back(pos.key());
            StateInfo st;
            pos.make_move(m, st);
        }
        if (!ok) {
            ++unreadable;
            continue;
        }
        if (pos.in_check(pos.side_to_move())) continue;  // no static evaluation at the root
        nodes += sample_root(searcher, sampler, pos, history, budget());
        ++done;
    }
    log << "info string treesample: " << done << " positions from " << games.size() << " games (" << unreadable
        << " unreadable), " << nodes << " nodes, " << sampler.written() << " lines (" << sampler.anchors() << " anchors) written to " << o.out
        << std::endl;
}

void eval_fens(Searcher& searcher, const EvalFensOptions& o, std::ostream& log) {
    std::ifstream in(o.in);
    std::ofstream out(o.out);
    if (!in || !out) {
        log << "info string evalfens: cannot read " << o.in << " or write " << o.out << std::endl;
        return;
    }
    std::string line;
    std::uint64_t index = 0, done = 0, bad = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || index++ < o.skip) continue;
        if (o.count && done + bad >= o.count) break;
        Position pos;
        std::vector<std::uint64_t> history;
        if (!read_position(position_field(line), pos, history) || pos.in_check(pos.side_to_move())) {
            ++bad;
            continue;
        }
        if (o.nodes == 0) {  // the raw evaluation only (test 194): qs and search written as 0
            if (done + bad == 0) searcher.new_game();  // no search runs, so correction history stays empty
            const Searcher::RootEval root = searcher.root_eval(pos);
            out << line << ';' << root.static_eval - root.correction << ";0;0\n";
            ++done;
            continue;
        }
        searcher.new_game();
        const Searcher::RootEval root = searcher.root_eval(pos);
        const int raw = root.static_eval - root.correction;
        const int qs = searcher.quiescence(pos, history);
        searcher.new_game();
        SearchLimits limits;
        limits.nodes = o.nodes;
        searcher.search(pos, limits, history, false);
        out << line << ';' << raw << ';' << qs << ';' << searcher.last_score() << '\n';
        ++done;
    }
    log << "info string evalfens: " << done << " positions measured, " << bad
        << " left out (unreadable or in check), written to " << o.out << std::endl;
}

void label_fens(Searcher& searcher, const LabelFensOptions& o, std::ostream& log) {
    std::ifstream in(o.in);
    std::ofstream out(o.out);
    if (!in || !out) {
        log << "info string labelfens: cannot read " << o.in << " or write " << o.out << std::endl;
        return;
    }
    std::string line;
    std::uint64_t index = 0, seen = 0, written = 0, unreadable = 0, in_check = 0, decisive = 0, noisy = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line == "\r" || index++ < o.skip) continue;
        if (o.count && seen >= o.count) break;
        ++seen;
        Position pos;
        std::vector<std::uint64_t> history;
        if (!read_position(position_field(line), pos, history)) {
            ++unreadable;
            continue;
        }
        if (pos.in_check(pos.side_to_move())) {
            ++in_check;
            continue;
        }
        if ((seen - 1) % 1000 == 0) searcher.new_game();
        const std::string fen = pos.fen();
        const bool white = pos.side_to_move() == Color::White;
        SearchLimits limits;
        limits.nodes = o.nodes;
        const Move bm = searcher.search(pos, limits, history, false);
        const int score = searcher.last_score();
        if (std::abs(score) >= Searcher::DECISIVE_BOUND) {
            ++decisive;
            continue;
        }
        // As datatext's quiet filter: a capture, en passant or a promotion for the best move.
        if (pos.piece_at(bm.to()) != NO_PIECE || bm.is_en_passant() || bm.promotion() != PieceType::None) {
            ++noisy;
            continue;
        }
        out << fen << " | " << (white ? score : -score) << " | 0.5\n";
        ++written;
    }
    log << "info string labelfens: " << written << " written of " << seen << " (left out: unreadable " << unreadable
        << ", in check " << in_check << ", decisive " << decisive << ", noisy best move " << noisy << ") to " << o.out
        << std::endl;
}

void perturb_fens(const PerturbOptions& o, std::ostream& log) {
    std::ifstream in(o.in);
    std::ofstream out(o.out);
    if (!in || !out) {
        log << "info string perturb: cannot read " << o.in << " or write " << o.out << std::endl;
        return;
    }
    std::mt19937_64 rng(o.seed);
    std::string line;
    std::uint64_t written = 0, ended = 0, unreadable = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line == "\r") continue;
        Position pos;
        std::vector<std::uint64_t> history;
        if (!read_position(position_field(line), pos, history)) {
            ++unreadable;
            continue;
        }
        bool ok = true;
        for (int i = 0; i < o.plies && ok; ++i) {
            MoveList moves;
            int count = 0;
            generate_legal(pos, moves, count);
            if (count == 0) {
                ok = false;
                break;
            }
            StateInfo st;
            pos.make_move(moves[static_cast<int>(rng() % static_cast<std::uint64_t>(count))], st);
        }
        if (!ok) {
            ++ended;
            continue;
        }
        out << pos.fen() << '\n';
        ++written;
    }
    log << "info string perturb: " << written << " positions written (" << ended << " games ended on the way, "
        << unreadable << " unreadable) to " << o.out << std::endl;
}

// ---- Tree-position tags (tree_tag.h; ROADMAP, "Tree-position datagen: the design") ----

const char* TreeTagger::stratum_name(int s) {
    static const char* const names[STRATA] = {"q", "m1-3", "m4-6", "m7-9", "m10-13", "m14-20", "m21+"};
    return s >= 0 && s < STRATA ? names[s] : "?";
}

namespace {
template <class T> void put(std::string& b, T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }
std::int16_t clamp16(int v) { return static_cast<std::int16_t>(v > 32000 ? 32000 : v < -32000 ? -32000 : v); }

// One record, TreeTagger::RECORD_BYTES (136), little-endian: the board (32), the key (8), kind, node type, flags,
// depth (i8), ply (u16), raw eval, correction, eval, alpha, beta (i16 each), the hash bound (u8) and depth (i8), the
// stand pat's eval - beta (i16) and cut (u8), the node's bound (u8: 0 fail low, 1 exact, 2 fail high), score (i16),
// subtree nodes (u32), the sampling probability (f32), then per heuristic (prune::Heuristic) tried (16 x u8), fired
// (16 x u8) and the nearest distance (16 x i16; 32767 none).
void put_record(std::string& b, const TreeTag& t, int bound, int score, std::uint64_t nodes) {
    const std::size_t start = b.size();
    b.append(reinterpret_cast<const char*>(t.board), 32);
    put(b, t.key);
    put(b, static_cast<std::uint8_t>(t.kind));
    put(b, t.node_type);
    put(b, t.flags);
    put(b, static_cast<std::int8_t>(std::clamp(t.depth, -128, 127)));
    put(b, static_cast<std::uint16_t>(std::clamp(t.ply, 0, 65535)));
    put(b, clamp16(t.raw_eval));
    put(b, clamp16(t.correction));
    put(b, clamp16(t.eval));
    put(b, clamp16(t.alpha));
    put(b, clamp16(t.beta));
    put(b, t.tt_bound);
    put(b, static_cast<std::int8_t>(std::clamp(t.tt_depth, -128, 127)));
    put(b, t.stand_pat);
    put(b, static_cast<std::uint8_t>(t.stand_pat_cut));
    put(b, static_cast<std::uint8_t>(bound));
    put(b, clamp16(score));
    put(b, static_cast<std::uint32_t>(std::min<std::uint64_t>(nodes, 0xffffffffULL)));
    put(b, t.prob);
    b.append(reinterpret_cast<const char*>(t.tried), 16);
    b.append(reinterpret_cast<const char*>(t.fired), 16);
    for (const std::int16_t d : t.nearest) put(b, d);
    if (b.size() - start != static_cast<std::size_t>(TreeTagger::RECORD_BYTES)) std::abort();
}
}  // namespace

void TreeTagger::add(const TreeTag& t, int score, std::uint64_t nodes) {
    const int bound = score <= t.alpha_in ? 0 : score >= t.beta_in ? 2 : 1;
    put_record(records_, t, bound, score, nodes);
    ++sampled_[stratum(t.kind, t.depth)];
}

void TreeTagger::add_game_position(const Position& pos, int raw_eval) {
    TreeTag t;
    t.kind = 'g';
    t.raw_eval = t.eval = raw_eval;
    t.key = pos.key();
    tree_board_record(pos, t.board);
    put_record(records_, t, 1, raw_eval, 0);
}

void TreeTagger::end_root(const TreeRoot& r) {
    std::string block;
    put(block, r.game);
    put(block, r.ply);
    put(block, r.source);
    put(block, r.colour);
    put(block, r.result);
    put(block, r.faithful);
    put(block, r.nodes);
    put(block, r.searched);
    put(block, static_cast<std::uint32_t>(records_.size() / RECORD_BYTES));
    block += records_;
    out_.write("FCTT", 4);
    const std::uint16_t version = 2;  // 2: the boards carry the state (tree_board_record)
    const std::uint32_t bytes = static_cast<std::uint32_t>(block.size());
    out_.write(reinterpret_cast<const char*>(&version), 2);
    out_.write(reinterpret_cast<const char*>(&bytes), 4);
    out_.write(block.data(), static_cast<std::streamsize>(block.size()));
    out_.flush();
    written_ += records_.size() / RECORD_BYTES;
    records_.clear();
}

namespace {
// A fastchess game: its tags, and each move (UCI) with its node count (n= in its comment; 0: none, as a book move).
struct ReplayGame {
    std::string white, black, result, fen, time_control;
    std::vector<std::string> moves;
    std::vector<std::uint64_t> nodes;
    std::vector<std::string> comments;  // each move's comment as written (score/depth time, n=...)
};

// A move's time in ms from its comment ("+0.44/14 0.073s, n=85478"); -1: none (a book move).
long long comment_ms(const std::string& c) {
    const auto s = c.find("s,");
    if (s == std::string::npos) return -1;
    std::size_t b = s;
    while (b > 0 && (std::isdigit(static_cast<unsigned char>(c[b - 1])) || c[b - 1] == '.')) --b;
    if (b == s) return -1;
    return static_cast<long long>(std::strtod(c.c_str() + b, nullptr) * 1000.0 + 0.5);
}

std::vector<ReplayGame> read_replay_games(std::istream& in) {
    std::vector<ReplayGame> games;
    std::string line;
    ReplayGame g;
    bool in_moves = false;
    auto flush = [&] {
        if (!g.moves.empty()) games.push_back(g);
        g = ReplayGame{};
    };
    auto parse_movetext = [&](const std::string& t) {
        std::size_t i = 0;
        while (i < t.size()) {
            const char c = t[i];
            if (c == '{') {
                const std::size_t e = t.find('}', i);
                const std::string comment = t.substr(i + 1, (e == std::string::npos ? t.size() : e) - i - 1);
                if (const auto n = comment.find("n="); n != std::string::npos && !g.nodes.empty())
                    g.nodes.back() = std::strtoull(comment.c_str() + n + 2, nullptr, 10);
                if (!g.comments.empty()) g.comments.back() = comment;
                i = e == std::string::npos ? t.size() : e + 1;
                continue;
            }
            if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }
            std::size_t e = i;
            while (e < t.size() && !std::isspace(static_cast<unsigned char>(t[e])) && t[e] != '{') ++e;
            const std::string tok = t.substr(i, e - i);
            i = e;
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") continue;
            if (!tok.empty() && std::isdigit(static_cast<unsigned char>(tok[0])) && tok.find('.') != std::string::npos)
                continue;  // a move number
            g.moves.push_back(tok);
            g.nodes.push_back(0);
            g.comments.emplace_back();
        }
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line[0] == '[') {
            if (in_moves) { flush(); in_moves = false; }
            const auto q1 = line.find('"'), q2 = line.rfind('"');
            const std::string name = line.substr(1, line.find(' ') - 1);
            const std::string value = q1 != std::string::npos && q2 > q1 ? line.substr(q1 + 1, q2 - q1 - 1) : "";
            if (name == "White") g.white = value;
            else if (name == "Black") g.black = value;
            else if (name == "Result") g.result = value;
            else if (name == "FEN") g.fen = value;
            else if (name == "TimeControl") g.time_control = value;
            continue;
        }
        if (line.empty()) continue;
        in_moves = true;
        parse_movetext(line);
    }
    flush();
    return games;
}

bool play_uci(Position& pos, const std::string& uci, Move& m) {
    MoveList moves;
    int count = 0;
    generate_legal(pos, moves, count);
    for (int i = 0; i < count; ++i)
        if (pos.move_to_uci(moves[i]) == uci) {
            m = moves[i];
            return true;
        }
    return false;
}
}  // namespace

void tree_replay(Searcher& searcher, const TreeReplayOptions& o, std::ostream& log) {
    if (!CONT_LOG_BUILD) {
        log << "info string treereplay needs a build configured with -DCONT_LOG=ON" << std::endl;
        return;
    }
    std::ifstream file(o.in);
    std::ofstream out(o.out + ".fctt", std::ios::out | std::ios::binary);
    std::ofstream roots(o.out + ".roots.tsv");
    if (!file || !out || !roots) {
        log << "info string treereplay: cannot read " << o.in << " or write " << o.out << ".*" << std::endl;
        return;
    }
    roots << "game\tply\tcolour\tsource\tresult\tnodes\tsearched\tfaithful\tgame_move\treplay_move\trecords\treplay_score\tgame_comment\n";
    const std::vector<ReplayGame> games = read_replay_games(file);
    TreeTagger tagger(out, o.rates, o.seed);
    std::uint64_t searches = 0, faithful = 0, unparsed = 0, soft_at_2048 = 0;
    int gi = 0;
    for (const ReplayGame& g : games) {
        if (o.games && gi >= o.games) break;
        ++gi;
        for (int colour = 0; colour < 2; ++colour) {
            const std::string& name = colour == 0 ? g.white : g.black;
            if (name.find(o.player) == std::string::npos) continue;
            std::uint8_t result = 3;  // from this side's view
            if (g.result == "1/2-1/2") result = 1;
            else if (g.result == "1-0") result = colour == 0 ? 2 : 0;
            else if (g.result == "0-1") result = colour == 0 ? 0 : 2;
            Position pos;
            if (g.fen.empty()) pos.set_startpos();
            else if (!pos.set_fen(g.fen)) { ++unparsed; break; }
            std::vector<std::uint64_t> history;
            searcher.new_game();  // fastchess's ucinewgame: a fresh hash and histories
            // Both clocks, rebuilt from the time control and each move's time (fastchess: the time used, then the
            // increment), to tell a hard stop from a soft one where the node count can't (below).
            long long clock[2], inc_ms = 0;
            {
                const std::string& tc = g.time_control;
                const auto plus = tc.find('+');
                const double base = tc.empty() ? 0.0 : std::strtod(tc.c_str(), nullptr);
                inc_ms = plus == std::string::npos ? 0 : static_cast<long long>(std::strtod(tc.c_str() + plus + 1, nullptr) * 1000.0 + 0.5);
                clock[0] = clock[1] = static_cast<long long>(base * 1000.0 + 0.5);
            }
            for (std::size_t i = 0; i < g.moves.size(); ++i) {
                const bool ours = static_cast<int>(pos.side_to_move()) == colour;
                const int mover = static_cast<int>(pos.side_to_move());
                const long long used_ms = comment_ms(g.comments[i]);
                Move game_move;
                if (!play_uci(pos, g.moves[i], game_move)) { ++unparsed; break; }
                if (ours && g.nodes[i] > 0) {
                    TreeRoot r;
                    r.game = static_cast<std::uint32_t>(gi);
                    r.ply = static_cast<std::uint16_t>(i);
                    r.source = static_cast<std::uint8_t>(o.source);
                    r.colour = static_cast<std::uint8_t>(colour);
                    r.result = result;
                    r.nodes = g.nodes[i];
                    tagger.begin_root();
                    // The game's search stopped either between iterations (the soft limit: n nodes all searched,
                    // so the replay's limit is n + 1: should_stop counts the node that reaches the limit and cuts it)
                    // or mid-iteration on the hard limit, which is read only when the count is a multiple of 2048
                    // (should_stop: the n-th node cut, so the limit is n).
                    // A multiple of 2048 is a hard stop only if the move used its hard limit: a soft stop lands on
                    // one too, 1 in 2048 (test 280's two divergent games); the hard limit from the rebuilt clocks.
                    SearchLimits limits;
                    bool hard = false;
                    if (g.nodes[i] % 2048 == 0) {
                        SearchLimits on_clock;
                        on_clock.time[0] = static_cast<int>(clock[0]);
                        on_clock.time[1] = static_cast<int>(clock[1]);
                        on_clock.inc[0] = on_clock.inc[1] = static_cast<int>(inc_ms);
                        const long long limit_ms = searcher.hard_limit_ms(pos, on_clock);
                        hard = used_ms < 0 || g.time_control.empty() || used_ms >= limit_ms;
                        if (!hard) ++soft_at_2048;
                    }
                    limits.nodes = hard ? g.nodes[i] : g.nodes[i] + 1;
                    // A root with one legal move searched on the clock goes to depth 4 only (search.cpp's `forced`,
                    // which needs a clock): so here too, or the hash and histories differ from the game's afterwards.
                    {
                        MoveList legal;
                        int legal_count = 0;
                        generate_legal(pos, legal, legal_count);
                        if (legal_count == 1) limits.depth = 4;
                    }
                    searcher.set_tree_tags(&tagger);
                    const Move best = searcher.search(pos, limits, history, false);
                    searcher.set_tree_tags(nullptr);
                    r.searched = searcher.nodes();
                    r.faithful = best == game_move;
                    const Searcher::RootEval root = searcher.root_eval(pos);
                    tagger.add_game_position(pos, root.static_eval - root.correction);
                    const std::uint64_t before = tagger.written();
                    tagger.end_root(r);
                    ++searches;
                    faithful += r.faithful;
                    roots << gi << '\t' << i << '\t' << (colour ? 'b' : 'w') << '\t' << o.source << '\t'
                          << int(result) << '\t' << r.nodes << '\t' << r.searched << '\t' << int(r.faithful) << '\t'
                          << g.moves[i] << '\t' << (best == Move{} ? std::string("0000") : pos.move_to_uci(best))
                          << '\t' << tagger.written() - before << '\t' << searcher.last_score() << '\t'
                          << g.comments[i] << '\n';
                }
                if (used_ms >= 0) clock[mover] += inc_ms - used_ms;
                history.push_back(pos.key());
                StateInfo st;
                pos.make_move(game_move, st);
            }
        }
    }
    log << "info string treereplay: " << gi << " games, " << searches << " searches (" << faithful
        << " with the game's move), " << tagger.written() << " records to " << o.out << ".fctt; " << unparsed
        << " games cut short (an unparsed move); " << soft_at_2048
        << " soft stops at a multiple of 2048" << std::endl;
    for (int s = 0; s < TreeTagger::STRATA; ++s)
        log << "info string treereplay: stratum " << TreeTagger::stratum_name(s) << ": " << tagger.reads(s)
            << " reads, " << tagger.sampled(s) << " sampled" << std::endl;
}

namespace {
std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
template <class T> T get(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
}  // namespace

std::uint64_t tree_games(const TreeGamesOptions& opt, std::ostream& log) {
    if (std::filesystem::exists(opt.out)) {
        log << "info string treegames: " << opt.out << " exists (never overwritten)" << std::endl;
        return 0;
    }
    std::vector<std::uint64_t> pick;
    if (!opt.pick.empty()) {
        std::ifstream p(opt.pick);
        if (!p) {
            log << "info string treegames: can't read " << opt.pick << std::endl;
            return 0;
        }
        for (std::uint64_t v; p >> v;) pick.push_back(v);
        if (!std::is_sorted(pick.begin(), pick.end())) {
            log << "info string treegames: pick's ordinals must ascend" << std::endl;
            return 0;
        }
    }
    std::ofstream out(opt.out, std::ios::binary);
    if (!out) {
        log << "info string treegames: can't write " << opt.out << std::endl;
        return 0;
    }
    constexpr std::size_t ROOT_BYTES = 4 + 2 + 4 * 1 + 8 + 8 + 4;
    constexpr std::size_t R = static_cast<std::size_t>(TreeTagger::RECORD_BYTES);
    std::unordered_set<std::uint64_t> seen;
    std::uint64_t ordinal = 0, blocks = 0, old_blocks = 0, records = 0, written = 0, not_picked = 0, other_kind = 0,
                  dups = 0, capped = 0, bad = 0, no_moves = 0;
    std::size_t pick_at = 0;
    std::uint64_t by_kind[3] = {};  // m, q, g written
    for (const std::string& path : opt.in) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            log << "info string treegames: can't read " << path << ": stopped" << std::endl;
            return written;
        }
        for (;;) {
            char head[10];
            if (!in.read(head, 10)) break;
            if (std::memcmp(head, "FCTT", 4) != 0) {
                log << "info string treegames: " << path << ": no block at byte " << (static_cast<long long>(in.tellg()) - 10)
                    << ": stopped" << std::endl;
                return written;
            }
            const auto version = get<std::uint16_t>(head + 4);
            std::string body(get<std::uint32_t>(head + 6), '\0');
            if (!in.read(body.data(), static_cast<std::streamsize>(body.size()))) break;  // a block cut short
            ++blocks;
            if (body.size() < ROOT_BYTES) break;
            const char* b = body.data();
            const auto root_ply = get<std::uint16_t>(b + 4);
            const auto colour = static_cast<unsigned char>(b[7]), result = static_cast<unsigned char>(b[8]);
            const auto n = get<std::uint32_t>(b + ROOT_BYTES - 4);
            if (body.size() != ROOT_BYTES + n * R) {
                log << "info string treegames: " << path << ": a block's size disagrees: stopped" << std::endl;
                return written;
            }
            records += n;
            if (version < 2) {  // no state in the boards
                ++old_blocks;
                ordinal += n;
                continue;
            }
            // FunComp's colour and result -> the game's from White's view.
            const DataResult game_result =
                result > 2 ? DataResult::None
                : result == 1 ? DataResult::Draw
                : ((result == 2) == (colour == 0)) ? DataResult::WhiteWin : DataResult::BlackWin;
            std::vector<std::pair<std::uint64_t, std::uint32_t>> cand;  // (the cap's hash, record) of this root
            for (std::uint32_t i = 0; i < n; ++i, ++ordinal) {
                const char* r = b + ROOT_BYTES + i * R;
                if (!pick.empty()) {
                    while (pick_at < pick.size() && pick[pick_at] < ordinal) ++pick_at;
                    if (pick_at == pick.size() || pick[pick_at] != ordinal) {
                        ++not_picked;
                        continue;
                    }
                }
                if (opt.kinds.find(r[40]) == std::string::npos) {
                    ++other_kind;
                    continue;
                }
                const auto key = get<std::uint64_t>(r + 32);
                if (opt.dedup && seen.count(key)) {
                    ++dups;
                    continue;
                }
                cand.push_back({mix64(key), i});
                if (opt.dedup) seen.insert(key);
            }
            if (opt.cap > 0 && cand.size() > static_cast<std::size_t>(opt.cap)) {
                std::nth_element(cand.begin(), cand.begin() + opt.cap, cand.end());
                capped += cand.size() - static_cast<std::size_t>(opt.cap);
                // Capped keys leave the dedup set: another root may keep them.
                if (opt.dedup)
                    for (std::size_t k = static_cast<std::size_t>(opt.cap); k < cand.size(); ++k)
                        seen.erase(get<std::uint64_t>(b + ROOT_BYTES + cand[k].second * R + 32));
                cand.resize(static_cast<std::size_t>(opt.cap));
                std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
            }
            const std::uint64_t first = ordinal - n;
            for (const auto& c : cand) {
                const char* r = b + ROOT_BYTES + c.second * R;
                const auto key = get<std::uint64_t>(r + 32);
                const char kind = r[40];
                const int ply = get<std::uint16_t>(r + 44);
                std::string fen;
                Position pos;
                if (!tree_board_fen(reinterpret_cast<const unsigned char*>(r), (root_ply + ply) / 2 + 1, fen) ||
                    !pos.set_fen(fen) || pos.key() != key) {
                    if (bad++ < 5) log << "info string treegames: record " << first + c.second << " doesn't decode (" << fen << ")" << std::endl;
                    continue;
                }
                MoveList legal;
                int count = 0;
                generate_legal(pos, legal, count);
                if (count == 0) {
                    ++no_moves;
                    continue;
                }
                DataGame g;
                g.version = 3;
                g.worker = static_cast<std::uint16_t>(opt.worker);
                g.index = static_cast<std::uint32_t>(first + c.second);
                g.seed = key;
                g.opening = 3;
                g.fen = fen;
                g.result = game_result;
                g.end = DataEnd::External;
                g.plies = 0;
                DataRecord d;
                d.move = legal[0].data;
                d.score = get<std::int16_t>(r + 62);
                d.depth = static_cast<std::uint8_t>(std::clamp<int>(static_cast<std::int8_t>(r[43]), 0, 255));
                d.nodes = get<std::uint32_t>(r + 64);
                d.static_eval = get<std::int16_t>(r + 46);
                d.correction = get<std::int16_t>(r + 48);
                d.flags = pos.in_check(pos.side_to_move()) ? DF_IN_CHECK : 0;
                g.records.push_back(d);
                write_game(out, g);
                ++written;
                ++by_kind[kind == 'm' ? 0 : kind == 'q' ? 1 : 2];
            }
        }
    }
    log << "info string treegames: " << blocks << " blocks (" << old_blocks << " version 1, skipped), " << records
        << " records; written " << written << " (m " << by_kind[0] << ", q " << by_kind[1] << ", g " << by_kind[2]
        << "); not picked " << not_picked << ", other kinds " << other_kind << ", duplicates " << dups << ", capped "
        << capped << ", not decoded " << bad << ", no legal move " << no_moves << std::endl;
    return written;
}
