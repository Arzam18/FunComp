#include "cellrank.h"
#include "nnue.h"
#include "params.h"
#include "position.h"
#include "square_features.h"
#include "types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#ifdef FUNCOMP_RELPROFILE
#include <x86intrin.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

namespace {

using nnue::research::CellPosition;
constexpr int CELLS = sqfeat::RELATION_CELLS;

struct Sample {
    Position pos;
    std::string fen;
    CellPosition cp;  // its values are the current ones: every input but the dropped cells'
    double target = 0;
    double w = 1;     // 1 / its chance of being drawn (fire=): the weighted means estimate the pool's
    std::array<bool, CELLS> has{};
};

// A cell's drop from the current values: means over every position by weight, tails over the positions it is on.
struct Drop {
    double added = 0, moved = 0;     // the loss it adds and the mean |change| (cp), over every position
    double fired = 0;                // the weight of the positions it is on
    double moved_on = 0;             // the mean |change| where it is on (cp)
    double over50 = 0, over150 = 0;  // the share of the positions it is on moved by more than 50 and 150 cp
};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
int square_of(const std::string& m, std::size_t i) { return (m[i + 1] - '1') * 8 + (m[i] - 'a'); }

std::uint64_t mix(std::uint64_t x) {  // splitmix64's finaliser
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// One dump line: true for a held-out quiet position (the filter in cellrank.h), with its position, FEN and target.
// `result` is the game's (White's), set from "# game" lines (-1 before one or for an unknown result).
bool parse(const std::string& line, double& result, double wdl, double scale, Position& pos, std::string& fen, double& target) {
    if (line.rfind("# game", 0) == 0) {
        const auto r = line.find(" result=");
        const std::string tag = r == std::string::npos ? "" : line.substr(r + 8, line.find(' ', r + 8) - (r + 8));
        result = tag == "1-0" ? 1.0 : tag == "0-1" ? 0.0 : tag == "1/2-1/2" ? 0.5 : -1.0;
        return false;
    }
    if (line.empty() || line[0] == '#' || result < 0) return false;
    const auto bar = line.find(" | ");
    if (bar == std::string::npos) return false;
    // move score flags depth seldepth nodes tbhits pesto initiative mopup drawish static_eval correction qs
    std::istringstream c(line.substr(bar + 3));
    std::string move;
    long score = 0, flags = 0, x = 0, static_eval = 0, correction = 0, qs = 0;
    c >> move >> score >> flags;
    for (int k = 0; k < 8; ++k) c >> x;
    c >> static_eval >> correction >> qs;
    if (!c || (flags & (2 | 32)) || std::labs(score) >= 3000 || qs - static_eval > 50 || move.size() != 4) return false;
    fen = line.substr(0, bar);
    if (!pos.set_fen(fen)) return false;
    const int from = square_of(move, 0), to = square_of(move, 2);
    if (pos.piece_at(to) != NO_PIECE) return false;  // a capture
    if (pos.piece_at(from) != NO_PIECE && type_of(pos.piece_at(from)) == 0 && (from & 7) != (to & 7)) return false;  // en passant
    const double res = pos.side_to_move() == Color::White ? result : 1.0 - result;
    target = wdl * res + (1 - wdl) * sigmoid(static_cast<double>(score) / scale);
    return true;
}

}  // namespace

void cell_rank(const std::string& args) {
    std::map<std::string, std::string> kv;
    {
        std::istringstream ss(args);
        std::string tok;
        while (ss >> tok) {
            const auto eq = tok.find('=');
            if (eq != std::string::npos) kv[tok.substr(0, eq)] = tok.substr(eq + 1);
        }
    }
    const auto get = [&](const char* k, const char* d) {
        const auto it = kv.find(k);
        return it == kv.end() ? std::string(d) : it->second;
    };
    const std::string in = get("in", ""), out = get("out", ""), costs = get("costs", "");
    const std::size_t want = std::stoul(get("positions", "30000")), check = std::stoul(get("check", "300"));
    const std::size_t pool_cap = std::stoul(get("pool", "0"));
    const long every = std::max(1L, std::stol(get("every", "1")));
    const double wdl = std::stod(get("wdl", "0.40")), scale = std::stod(get("scale", "180")), nodes = std::stod(get("nodes", "0"));
    const double fire = std::stod(get("fire", "0")), floor = std::stod(get("floor", "0")), tailkeep = std::stod(get("tailkeep", "0"));
    const bool has_margin = kv.count("margin") > 0, force = get("force", "0") == "1", scale_only = get("stage", "") == "scale";
    const double margin = has_margin ? std::stod(get("margin", "0")) : 0.0;
    const std::uint64_t seed = std::stoull(get("seed", "220"));
    if (in.empty() || out.empty() || costs.empty() || nodes <= 0) {
        std::cout << "info string cellrank needs in=, out=, costs= and nodes=" << std::endl;
        return;
    }
    // exclude=<cells> (',' or '+'): cells the loaded net was trained without (the trainer's --cell-exclude, test 220's
    // iterations). relations() leaves them out from the start (their rows are untrained), every mask adds to them,
    // and the engine's RelationDrop (the option) is restored on the way out.
    std::array<bool, CELLS> excluded{};
    {
        std::string list = get("exclude", "");
        std::replace(list.begin(), list.end(), '+', ',');
        std::istringstream xs(list);
        for (std::string c; std::getline(xs, c, ',');)
            if (!c.empty() && std::stoi(c) >= 0 && std::stoi(c) < CELLS) excluded[static_cast<std::size_t>(std::stoi(c))] = true;
    }
    const bool any_excluded = std::any_of(excluded.begin(), excluded.end(), [](bool x) { return x; });
    struct Restore {
        std::array<bool, CELLS> drop;
        bool any;
        bool hybrid;
        ~Restore() {
            sqfeat::cell_drop = drop, sqfeat::cell_drop_any = any, nnue::relation_hybrid = hybrid;
            sqfeat::cells_changed();
        }
    } restore{sqfeat::cell_drop, sqfeat::cell_drop_any, nnue::relation_hybrid};
    nnue::relation_hybrid = false;  // every input in the lists, where cell_prepare() and the masks find them
    sqfeat::cell_drop = excluded;
    sqfeat::cell_drop_any = any_excluded;
    sqfeat::cells_changed();

    // Each cell's columns a node in the bench.
    std::array<double, CELLS> cost{};
    {
        std::ifstream f(costs);
        std::string line;
        int lines = 0;
        while (std::getline(f, line)) {
            std::istringstream ls(line);
            std::string w;
            int k = -1;
            unsigned long long a = 0, b = 0;
            if (ls >> w >> k >> a >> b && w == "cellcount" && k >= 0 && k < CELLS)
                cost[static_cast<std::size_t>(k)] = (static_cast<double>(a) + static_cast<double>(b)) / nodes, ++lines;
        }
        if (lines != CELLS) {
            std::cout << "info string cellrank: " << lines << " cellcount lines in " << costs << ", not " << CELLS << std::endl;
            return;
        }
    }
    // The drop candidates: cells saving at least `floor` columns a node (the author's safeguard for rare cells: every
    // cheaper cell stays).
    std::array<bool, CELLS> candidate{};
    for (int k = 0; k < CELLS; ++k)
        candidate[static_cast<std::size_t>(k)] = cost[static_cast<std::size_t>(k)] >= floor && !excluded[static_cast<std::size_t>(k)];
    // keep=<cells> (',' or '+'): never candidates (the author's choice, 11-20: the six still-rising cells).
    {
        std::string list = get("keep", "");
        std::replace(list.begin(), list.end(), '+', ',');
        std::istringstream ks(list);
        for (std::string c; std::getline(ks, c, ',');)
            if (!c.empty()) {
                const int k = std::stoi(c);
                if (k >= 0 && k < CELLS) candidate[static_cast<std::size_t>(k)] = false;
            }
    }
    // rare=R (with fire=): cells on under a share R of the pool's positions are never candidates (the truly rare,
    // nearly free); applied once the pool is counted.
    const double rare = std::stod(get("rare", "0"));

    // The held-out positions. With fire=0, the first `positions` of the filter (each `every`-th), weight 1. With
    // fire=F, a first pass over the pool (each `every`-th of the filter, up to pool=) counts each candidate's
    // positions; each position is then drawn with chance max(positions / pool, the largest min(1, F / count) of the
    // candidates on it) and weighted by 1 / that chance, so each candidate is on about F drawn positions (or all it
    // has) and the weighted means estimate the pool's (Horvitz-Thompson, in its ratio form).
    std::vector<double> chance;  // by pool position; empty with fire=0
    std::size_t pool = 0;
    std::array<double, CELLS> pool_count{};
    if (fire > 0) {
        std::vector<std::bitset<CELLS>> on;
        std::ifstream f(in);
        std::string line, fen;
        double result = -1, target = 0;
        long kept = 0;
        Position pos;
        CellPosition cp;
        while ((pool_cap == 0 || on.size() < pool_cap) && std::getline(f, line)) {
            if (!parse(line, result, wdl, scale, pos, fen, target)) continue;
            if (kept++ % every) continue;
            if (!nnue::research::cell_prepare(pos, cp)) {
                std::cout << "info string cellrank: the loaded network doesn't keep family R in its lists" << std::endl;
                return;
            }
            std::bitset<CELLS> b;
            for (std::size_t v = 0; v < 2; ++v)
                for (const auto cell : cp.cells[v]) b.set(cell);
            on.push_back(b);
        }
        pool = on.size();
        if (pool == 0) {
            std::cout << "info string cellrank: no positions in " << in << std::endl;
            return;
        }
        for (const auto& b : on)
            for (int k = 0; k < CELLS; ++k)
                if (b.test(static_cast<std::size_t>(k))) pool_count[static_cast<std::size_t>(k)] += 1;
        if (rare > 0)
            for (int k = 0; k < CELLS; ++k)
                if (pool_count[static_cast<std::size_t>(k)] < rare * static_cast<double>(pool)) candidate[static_cast<std::size_t>(k)] = false;
        const double q0 = std::min(1.0, static_cast<double>(want) / static_cast<double>(pool));
        std::array<double, CELLS> pk{};
        for (int k = 0; k < CELLS; ++k) {
            const auto u = static_cast<std::size_t>(k);
            pk[u] = candidate[u] && pool_count[u] > 0 ? std::min(1.0, fire / pool_count[u]) : 0.0;
        }
        chance.resize(pool);
        double expect = 0;
        for (std::size_t p = 0; p < pool; ++p) {
            double c = q0;
            for (int k = 0; k < CELLS; ++k)
                if (on[p].test(static_cast<std::size_t>(k))) c = std::max(c, pk[static_cast<std::size_t>(k)]);
            chance[p] = c;
            expect += c;
        }
        std::cout << "info string cellrank: pool " << pool << " positions, base chance " << q0 << ", about " << std::lround(expect)
                  << " to draw" << std::endl;
    }

    std::vector<Sample> s;
    s.reserve(want);
    {
        std::ifstream f(in);
        std::string line, fen;
        double result = -1, target = 0;
        long kept = 0;
        std::size_t ordinal = 0;
        Position pos;
        while (std::getline(f, line)) {
            if (fire > 0 ? ordinal >= pool : s.size() >= want) break;
            if (!parse(line, result, wdl, scale, pos, fen, target)) continue;
            if (kept++ % every) continue;
            const std::size_t o = ordinal++;
            double w = 1;
            if (fire > 0) {
                const double u = static_cast<double>(mix(o ^ (seed << 40)) >> 11) * 0x1.0p-53;
                if (u >= chance[o]) continue;
                w = 1.0 / chance[o];
            }
            Sample smp;
            smp.pos = pos;
            smp.fen = fen;
            smp.target = target;
            smp.w = w;
            if (!nnue::research::cell_prepare(pos, smp.cp)) {
                std::cout << "info string cellrank: the loaded network doesn't keep family R in its lists" << std::endl;
                return;
            }
            for (std::size_t v = 0; v < 2; ++v)
                for (const auto cell : smp.cp.cells[v]) smp.has[cell] = true;
            s.push_back(std::move(smp));
        }
    }
    const std::size_t n = s.size();
    const auto h = static_cast<std::size_t>(nnue::hidden());
    const double ns = params::nnue_scale;
    std::cout << "info string cellrank: " << n << " positions, NnueScale " << params::nnue_scale << ", wdl " << wdl << ", scale " << scale
              << std::endl;
    if (n == 0) return;
    double W = 0;
    for (const auto& x : s) W += x.w;
    {  // The drawn positions, for baseline.py --sample (any net's loss on the same positions and weights).
        std::ofstream f(out + "-sample.txt");
        f << "# " << n << " positions (fen, target, weight); fire " << fire << ", floor " << floor << ", pool " << pool << "\n";
        char row[64];
        for (const auto& x : s) {
            std::snprintf(row, sizeof row, "\t%.9f\t%.6f\n", x.target, x.w);
            f << x.fen << row;
        }
    }
    const auto loss = [&](int e, double t) {
        const double d = sigmoid(e / ns) - t;
        return d * d;
    };
    std::vector<std::int16_t> tmp(2 * h);

    // 1. The check: the prepared values less a mask's cells against relations() leaving them out, from scratch.
    {
        std::uint64_t r = 12345;
        long tried = 0, bad = 0;
        for (int m = 0; m < 24; ++m) {
            std::array<bool, CELLS> drop{};
            if (m >= 1 && m <= 12) drop[static_cast<std::size_t>((m * 14 + 3) % CELLS)] = true;
            if (m > 12)
                for (auto& d : drop) {
                    r = r * 6364136223846793005ULL + 1442695040888963407ULL;
                    d = (r >> 33) % 10 < 3;
                }
            for (int k = 0; k < CELLS; ++k) sqfeat::cell_drop[static_cast<std::size_t>(k)] = drop[static_cast<std::size_t>(k)] || excluded[static_cast<std::size_t>(k)];
            sqfeat::cell_drop_any = m > 0 || any_excluded;
            sqfeat::cells_changed();
            for (std::size_t p = 0; p < std::min(check, n); ++p) {
                const int e1 = nnue::evaluate(s[p].pos);
                std::copy(s[p].cp.values.begin(), s[p].cp.values.end(), tmp.begin());
                for (int k = 0; k < CELLS; ++k)
                    if (drop[static_cast<std::size_t>(k)] && s[p].has[static_cast<std::size_t>(k)]) nnue::research::cell_subtract(tmp.data(), s[p].cp, k);
                ++tried;
                if (nnue::research::cell_evaluate(s[p].pos, tmp.data()) != e1) ++bad;
            }
        }
        sqfeat::cell_drop = excluded;
        sqfeat::cell_drop_any = any_excluded;
        sqfeat::cells_changed();
        std::cout << "info string cellrank check: " << tried << " evaluations, " << bad << " differ" << std::endl;
        if (bad) return;
    }

    // The whole net's evaluations and losses, and each cell's positions.
    const bool mean = get("ablate", "zero") == "mean";
    const int threads = std::max(1, std::stoi(get("threads", "1")));
    std::vector<int> e(n);
    std::vector<double> l(n);
    std::array<std::vector<std::uint32_t>, CELLS> where;
    std::array<double, CELLS> inputs{}, freq{};
    double sum = 0;
    for (std::size_t p = 0; p < n; ++p) {
        e[p] = nnue::research::cell_evaluate(s[p].pos, s[p].cp.values.data());
        l[p] = loss(e[p], s[p].target);
        sum += s[p].w * l[p];
        for (std::size_t v = 0; v < 2; ++v)
            for (const auto cell : s[p].cp.cells[v]) inputs[cell] += s[p].w;
        for (int k = 0; k < CELLS; ++k) {
            const auto u = static_cast<std::size_t>(k);
            if (s[p].has[u]) where[u].push_back(static_cast<std::uint32_t>(p)), freq[u] += s[p].w;
        }
    }
    const double base = sum / W;
    double total_cost = 0;
    for (const double c : cost) total_cost += c;

    // With ablate=mean a dropped cell's share of both views' values is its mean over the positions (rounded, by
    // weight), not nothing: its information leaves and its average stays.
    std::vector<std::vector<std::int16_t>> means(CELLS);
    if (mean) {
        std::vector<double> total(2 * h);
        for (int k = 0; k < CELLS; ++k) {
            std::fill(total.begin(), total.end(), 0.0);
            for (const auto p : where[static_cast<std::size_t>(k)]) {
                std::fill(tmp.begin(), tmp.end(), std::int16_t{0});
                nnue::research::cell_subtract(tmp.data(), s[p].cp, k);  // less the cell's columns
                for (std::size_t i = 0; i < 2 * h; ++i) total[i] -= s[p].w * tmp[i];
            }
            means[static_cast<std::size_t>(k)].resize(2 * h);
            for (std::size_t i = 0; i < 2 * h; ++i) means[static_cast<std::size_t>(k)][i] = static_cast<std::int16_t>(std::lround(total[i] / W));
        }
    }
    // Position p's current values with cell k dropped, into `to`.
    const auto dropped = [&](std::size_t p, int k, std::int16_t* to) {
        std::copy(s[p].cp.values.begin(), s[p].cp.values.end(), to);
        if (s[p].has[static_cast<std::size_t>(k)]) nnue::research::cell_subtract(to, s[p].cp, k);
        if (mean)
            for (std::size_t i = 0; i < 2 * h; ++i) to[i] = static_cast<std::int16_t>(to[i] + means[static_cast<std::size_t>(k)][i]);
    };
    // The positions a cell's drop changes: those it is on (with a mean, every one, unless it is on none).
    const auto touched = [&](int k, auto&& f) {
        if (where[static_cast<std::size_t>(k)].empty()) return;
        if (mean)
            for (std::size_t p = 0; p < n; ++p) f(p);
        else
            for (const auto p : where[static_cast<std::size_t>(k)]) f(p);
    };
    const auto measure = [&](int k, std::vector<std::int16_t>& buf, Drop& d) {
        d = Drop{};
        const auto u = static_cast<std::size_t>(k);
        touched(k, [&](std::size_t p) {
            dropped(p, k, buf.data());
            const int e2 = nnue::research::cell_evaluate(s[p].pos, buf.data());
            const double w = s[p].w, ch = std::abs(e2 - e[p]);
            d.added += w * (loss(e2, s[p].target) - l[p]);
            d.moved += w * ch;
            if (s[p].has[u]) {
                d.fired += w;
                d.moved_on += w * ch;
                if (ch > 50) d.over50 += w;
                if (ch > 150) d.over150 += w;
            }
        });
        d.added /= W, d.moved /= W;
        if (d.fired > 0) d.moved_on /= d.fired, d.over50 /= d.fired, d.over150 /= d.fired;
    };
    // Every cell of `ks` measured, on `threads` threads (cell_evaluate() keeps its accumulator a thread).
    const auto measure_all = [&](const std::vector<int>& ks, std::vector<Drop>& ds) {
        ds.assign(ks.size(), Drop{});
        std::atomic<std::size_t> next{0};
        const auto work = [&] {
            std::vector<std::int16_t> buf(2 * h);
            for (std::size_t j = next++; j < ks.size(); j = next++) measure(ks[j], buf, ds[j]);
        };
        std::vector<std::thread> workers;
        for (int t = 1; t < threads; ++t) workers.emplace_back(work);
        work();
        for (auto& t : workers) t.join();
    };
    std::cout << "info string cellrank: ablation " << (mean ? "by the mean" : "by zero") << ", " << threads << " threads, the whole net's loss "
              << base << std::endl;
    std::string head;
    {
        char b[512];
        std::snprintf(b, sizeof b,
                      "# %zu positions (weight %.1f); ablation %s; fire %g, floor %g, tailkeep %g; the whole net's loss %.7f; family R's columns a node %.4f\n",
                      n, W, mean ? "mean" : "zero", fire, floor, tailkeep, base, total_cost);
        head = b;
    }

    // masks=<file>: each line a name and the cells it drops ("tsc 60,61,...", # for comments), each evaluated as a
    // whole set (a set's loss doesn't depend on the order of its drops), then the run stops. Writes <out>-masks.tsv.
    if (const std::string mf = get("masks", ""); !mf.empty()) {
        std::ifstream mi(mf);
        std::ofstream mo(out + "-masks.tsv");
        mo << head << "mask\tcells\tcolumns a node dropped\tcolumns a node left\tloss rise (1e-6)\n";
        std::string line;
        while (std::getline(mi, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string name, list;
            ls >> name >> list;
            std::array<bool, CELLS> drop{};
            int count = 0;
            double dropped_cols = 0;
            std::istringstream cs(list);
            for (std::string c; std::getline(cs, c, ',');) {
                if (c.empty()) continue;
                const int k = std::stoi(c);
                if (k < 0 || k >= CELLS || drop[static_cast<std::size_t>(k)]) continue;
                drop[static_cast<std::size_t>(k)] = true, ++count, dropped_cols += cost[static_cast<std::size_t>(k)];
            }
            double all = 0;
            for (std::size_t p = 0; p < n; ++p) {
                std::copy(s[p].cp.values.begin(), s[p].cp.values.end(), tmp.begin());
                for (int k = 0; k < CELLS; ++k) {
                    const auto u = static_cast<std::size_t>(k);
                    if (!drop[u]) continue;
                    if (s[p].has[u]) nnue::research::cell_subtract(tmp.data(), s[p].cp, k);
                    if (mean && !where[u].empty())
                        for (std::size_t i = 0; i < 2 * h; ++i) tmp[i] = static_cast<std::int16_t>(tmp[i] + means[u][i]);
                }
                all += s[p].w * loss(nnue::research::cell_evaluate(s[p].pos, tmp.data()), s[p].target);
            }
            const double rise = (all / W - base) * 1e6;
            char row[256];
            std::snprintf(row, sizeof row, "%s\t%d\t%.4f\t%.4f\t%.1f\n", name.c_str(), count, dropped_cols, total_cost - dropped_cols, rise);
            mo << row << std::flush;
            std::cout << "info string cellrank mask " << name << ": " << count << " cells, " << total_cost - dropped_cols << " columns a node left, the rise "
                      << rise << std::endl;
        }
        if (get("stage", "") != "cells") return;  // stage=cells: each cell alone after the masks (test 220's trajectory)
    }

    // 2. The scale check (test 220): every cell dropped at once. It passes when the rise is at most 3 times the net's
    // margin over a net trained without the relations (margin=, 1e-6, from baseline.py --sample on <out>-sample.txt),
    // or 3 times 373 (t203-tcx's margin over t172-l0), the larger.
    {
        double all = 0;
        for (std::size_t p = 0; p < n; ++p) {
            std::copy(s[p].cp.values.begin(), s[p].cp.values.end(), tmp.begin());
            for (int k = 0; k < CELLS; ++k) {
                const auto u = static_cast<std::size_t>(k);
                if (s[p].has[u]) nnue::research::cell_subtract(tmp.data(), s[p].cp, k);
                if (mean && !where[u].empty())
                    for (std::size_t i = 0; i < 2 * h; ++i) tmp[i] = static_cast<std::int16_t>(tmp[i] + means[u][i]);
            }
            all += s[p].w * loss(nnue::research::cell_evaluate(s[p].pos, tmp.data()), s[p].target);
        }
        const double rise = (all / W - base) * 1e6, limit = 3 * std::max(margin, 373.0);
        std::ofstream f(out + "-scale.txt");
        f << head << "every cell dropped: loss " << all / W << ", the rise " << rise << " (1e-6)\n";
        std::cout << "info string cellrank scale: every cell dropped, the rise " << rise << " (1e-6)";
        if (has_margin) {
            f << "margin " << margin << ", the limit " << limit << ": " << (rise <= limit ? "passes" : "fails") << " ("
              << rise / std::max(margin, 1e-9) << " times the margin)\n";
            std::cout << "; the margin " << margin << ", the limit " << limit << ": " << (rise <= limit ? "passes" : "fails");
        }
        std::cout << std::endl;
        if (scale_only) return;
        if (has_margin && rise > limit && !force) {
            std::cout << "info string cellrank: the scale check fails, no ranking (force=1 runs it anyway)" << std::endl;
            return;
        }
    }

    // 3. Each cell alone.
    {
        std::vector<int> ks(CELLS);
        for (int k = 0; k < CELLS; ++k) ks[static_cast<std::size_t>(k)] = k;
        std::vector<Drop> ds;
        measure_all(ks, ds);
        std::ofstream f(out + "-cells.tsv");
        f << head;
        f << "cell\tname\tinputs a view\tpositions\tdrawn on\tpool on\tcolumns a node\tcandidate\tloss added (1e-6)\tmean |change| cp"
             "\tmean |change| on cp\tover 50 on\tover 150 on\tloss a column (1e-6)\n";
        for (int k = 0; k < CELLS; ++k) {
            const auto u = static_cast<std::size_t>(k);
            char row[640];
            std::snprintf(row, sizeof row, "%d\t%s\t%.4f\t%.5f\t%zu\t%.0f\t%.4f\t%d\t%.3f\t%.3f\t%.2f\t%.5f\t%.5f\t%.3f\n", k,
                          sqfeat::relation_cell_name(k).c_str(), inputs[u] / (2.0 * W), freq[u] / W, where[u].size(), pool_count[u], cost[u],
                          candidate[u] ? 1 : 0, ds[u].added * 1e6, ds[u].moved, ds[u].moved_on, ds[u].over50, ds[u].over150,
                          cost[u] > 0 ? ds[u].added * 1e6 / cost[u] : 0.0);
            f << row;
        }
        std::cout << "info string cellrank: each cell alone written to " << out << "-cells.tsv" << std::endl;
        if (get("stage", "") == "cells") return;  // no elimination
    }

    // 4. The elimination over the candidates: each step the cell adding least loss for the columns it saves, of those
    // not kept by their tails (tailkeep=T: a cell moving the evaluation by more than 150 cp on a share T or more of the
    // positions it is on stays; measured again each step), until none is left to drop.
    std::vector<int> left;
    for (int k = 0; k < CELLS; ++k) {
        const auto u = static_cast<std::size_t>(k);
        if (candidate[u] && (!where[u].empty() || cost[u] > 0)) left.push_back(k);
    }
    std::ofstream f(out + "-path.tsv");
    f << head;
    f << "step\tcell\tname\tloss added (1e-6)\tcolumns a node saved\tloss over the whole net's (1e-6)\tcolumns a node left\tshare of columns left"
         "\tmean |change| on cp\tover 50 on\tover 150 on\tkept by tail\n";
    double now = base, cols = total_cost;
    std::vector<Drop> ds;
    std::vector<int> kept_by_tail;
    for (int step = 1; !left.empty(); ++step) {
        measure_all(left, ds);
        std::size_t best = left.size();
        double best_score = std::numeric_limits<double>::infinity();
        kept_by_tail.clear();
        for (std::size_t j = 0; j < left.size(); ++j) {
            if (tailkeep > 0 && ds[j].over150 >= tailkeep) {
                kept_by_tail.push_back(left[j]);
                continue;
            }
            const double score = ds[j].added / std::max(cost[static_cast<std::size_t>(left[j])], 1e-6);
            if (score < best_score) best_score = score, best = j;
        }
        if (best == left.size()) break;  // every cell left is kept by its tail
        const int k = left[best];
        const Drop d = ds[best];
        touched(k, [&](std::size_t p) {
            dropped(p, k, tmp.data());
            std::copy(tmp.begin(), tmp.end(), s[p].cp.values.begin());
            e[p] = nnue::research::cell_evaluate(s[p].pos, s[p].cp.values.data());
            const double l2 = loss(e[p], s[p].target);
            now += s[p].w * (l2 - l[p]) / W;
            l[p] = l2;
        });
        left.erase(left.begin() + static_cast<std::ptrdiff_t>(best));
        const auto u = static_cast<std::size_t>(k);
        cols -= cost[u];
        char row[640];
        std::snprintf(row, sizeof row, "%d\t%d\t%s\t%.3f\t%.4f\t%.3f\t%.4f\t%.4f\t%.2f\t%.5f\t%.5f\t%zu\n", step, k,
                      sqfeat::relation_cell_name(k).c_str(), d.added * 1e6, cost[u], (now - base) * 1e6, std::max(cols, 0.0),
                      total_cost > 0 ? std::max(cols, 0.0) / total_cost : 0.0, d.moved_on, d.over50, d.over150, kept_by_tail.size());
        f << row << std::flush;
    }
    // What stays: the cells that were never candidates (under the floor, keep=, rare=), and those kept by their
    // tails at the end.
    f << "# kept, never candidates (the floor, keep=, rare=):";
    for (int k = 0; k < CELLS; ++k)
        if (!candidate[static_cast<std::size_t>(k)]) f << ' ' << k;
    f << "\n# kept by their tails:";
    for (const int k : kept_by_tail) f << ' ' << k;
    f << "\n";
    std::cout << "info string cellrank: the candidates dropped, the loss " << now << " (the whole net's " << base << "); "
              << kept_by_tail.size() << " kept by their tails" << std::endl;
    std::cout << "info string cellrank: the elimination written to " << out << "-path.tsv" << std::endl;
}

// relcost (test 268; the author, 11-27: "time each family's detection. Keep it segregated from the column cost"):
// family R's detection, apart from its columns. "relcost fens=<file> [passes=5] [drop=<cells>]": positions one a
// line, a FEN or a tree sample's kind;depth;ply;eval;fen (kinds m and q, where the search reads its static eval;
// tree_sample.h); for each family set, the time of what an evaluation finds for it: relation_pairs() once a position
// and relations() for both views from those pairs (nnue.cpp's extra_inputs() with relation_pairs_of()), best of
// `passes`, this thread alone. The sets: the whole of tscxpeagmk; tsc; xpeagmk; each family alone; the whole less
// each family (its marginal: what dropping the whole family saves, shared work counted where it goes); with drop=,
// the whole with RelationDrop's filter on those cells (the filter's own cost). Nanoseconds a position, the inputs a
// view, and a checksum so nothing is optimised away. walk=1: the extras by the walk over the board (test 269's
// before; tests 269-270: the extras, the passers' geometry and king attack geometry); split=1: the whole set's time
// split by relation_pairs(), the views and the sort; check=1: test 269's check instead of the times (the extras from the board's lists against the walk). The columns' cost isn't here: the cell ranking's columns a node,
// priced apart.
void relation_costs(const std::string& args) {
    std::string file;
    int passes = 5;
    std::string drop;
    bool walk = false, check = false, split = false;
    {
        std::istringstream ss(args);
        std::string tok;
        while (ss >> tok) {
            const auto eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "fens") file = v;
            else if (k == "passes") passes = std::max(1, std::stoi(v));
            else if (k == "drop") drop = v;
            else if (k == "walk") walk = v == "1";
            else if (k == "check") check = v == "1";
            else if (k == "split") split = v == "1";
        }
    }
    std::ifstream in(file);
    if (!in) {
        std::cout << "info string relcost: cannot read " << file << std::endl;
        return;
    }
    std::vector<Position> positions;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::string fen = line;
        const auto semi = line.rfind(';');
        if (semi != std::string::npos) {
            if (line[0] != 'm' && line[0] != 'q') continue;
            fen = line.substr(semi + 1);
        }
        Position pos;
        if (!pos.set_fen(fen) || !pos.pieces(WK) || !pos.pieces(BK)) continue;
        positions.push_back(pos);
    }
    if (positions.empty()) {
        std::cout << "info string relcost: no positions in " << file << std::endl;
        return;
    }
    // Each view's flip as the mirrored layouts': its king on files e-h from its own side.
    std::vector<std::array<int, 2>> flips(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i)
        for (int c = 0; c < 2; ++c) {
            const Color v = static_cast<Color>(c);
            const int s = std::countr_zero(positions[i].pieces(static_cast<Piece>(piece_index(v, static_cast<PieceType>(5)))));
            const int sv = v == Color::White ? s : s ^ 56;
            flips[i][static_cast<std::size_t>(c)] = (sv & 7) > 3 ? 7 : 0;
        }
    std::vector<std::uint32_t> out(2 * sqfeat::RELATION_MAX + 64);
    // One pass over every position for `bits`: nanoseconds a position, inputs a view, the checksum.
    const auto pass = [&](unsigned bits, double& ns, double& inputs, std::uint64_t& sum) {
        sqfeat::RelationPairs pairs;
        std::uint64_t total = 0, h = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const Position& pos = positions[i];
            sqfeat::relation_pairs(pos, bits, pairs);
            for (int c = 0; c < 2; ++c) {
                const int n = sqfeat::relations(pos, bits, static_cast<Color>(c), flips[i][static_cast<std::size_t>(c)], out.data(), &pairs);
                total += static_cast<std::uint64_t>(n);
                h = h * 1000003u + (n ? out[static_cast<std::size_t>(n - 1)] : 0u) + static_cast<std::uint64_t>(n);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(positions.size());
        inputs = static_cast<double>(total) / (2.0 * static_cast<double>(positions.size()));
        sum = h;
    };
    const auto best = [&](unsigned bits, double& inputs, std::uint64_t& sum) {
        double b = 1e300;
        for (int p = 0; p < passes; ++p) {
            double ns = 0;
            pass(bits, ns, inputs, sum);
            b = std::min(b, ns);
        }
        return b;
    };
    struct Family {
        const char* name;
        unsigned bit;
    };
    const Family families[] = {{"t", sqfeat::RelThreats},  {"s", sqfeat::RelSupport}, {"x", sqfeat::RelExtras},
                               {"p", sqfeat::RelPawns},    {"e", sqfeat::RelEnPrise}, {"a", sqfeat::RelTactics},
                               {"g", sqfeat::RelGeometry}, {"m", sqfeat::RelTrapped}, {"k", sqfeat::RelKing}};
    constexpr unsigned TS = sqfeat::RelThreats | sqfeat::RelSupport;
    const unsigned all = sqfeat::RELATION_BITS;  // tscxpeagmk, c (the target-centred encoding) on
    if (check) {
        // Test 269's check: the extras from the board's lists against the walk, every position, both views and both
        // flips, for sets with and without the extras' neighbours, with the pairs given and found inside.
        const unsigned sets[] = {all,
                                 TS | sqfeat::RelCentred | sqfeat::RelExtras,
                                 sqfeat::RelThreats | sqfeat::RelCentred | sqfeat::RelExtras | sqfeat::RelKing,
                                 sqfeat::RelExtras,
                                 sqfeat::RelSupport | sqfeat::RelExtras,
                                 TS | sqfeat::RelCentred | sqfeat::RelGeometry | sqfeat::RelPawns,
                                 sqfeat::RelSupport | sqfeat::RelCentred | sqfeat::RelKing | sqfeat::RelTrapped};
        std::vector<std::uint32_t> a(2 * sqfeat::RELATION_MAX + 64), b(2 * sqfeat::RELATION_MAX + 64), c2(2 * sqfeat::RELATION_MAX + 64);
        std::uint64_t lists = 0, inputs_seen = 0, differ = 0, fallbacks = 0;
        sqfeat::RelationPairs pairs;
        for (std::size_t i = 0; i < positions.size(); ++i)
            for (const unsigned bits : sets) {
                sqfeat::relation_pairs(positions[i], bits, pairs);
                if (!pairs.extras_ready) ++fallbacks;
                for (int c = 0; c < 2; ++c)
                    for (const int flip : {0, 7}) {
                        const Color v = static_cast<Color>(c);
                        sqfeat::extras_by_walk = false;
                        const int na = sqfeat::relations(positions[i], bits, v, flip, a.data(), &pairs);
                        const int nc = sqfeat::relations(positions[i], bits, v, flip, c2.data(), nullptr);
                        sqfeat::extras_by_walk = true;
                        const int nb = sqfeat::relations(positions[i], bits, v, flip, b.data(), &pairs);
                        sqfeat::extras_by_walk = false;
                        ++lists;
                        inputs_seen += static_cast<std::uint64_t>(nb);
                        const bool same = na == nb && nc == nb && std::equal(a.begin(), a.begin() + na, b.begin()) &&
                                          std::equal(c2.begin(), c2.begin() + nc, b.begin());
                        if (!same && differ++ < 5)
                            std::cout << "info string relcheck: differs, bits " << bits << " view " << c << " flip " << flip << " ("
                                      << na << " against the walk's " << nb << "): " << positions[i].fen() << std::endl;
                    }
            }
        std::cout << "relcheck\t" << positions.size() << " positions\t" << lists << " lists\t" << inputs_seen << " inputs\t"
                  << differ << " differ\t" << fallbacks << " walked (lists overflowed)" << std::endl;
        return;
    }
    sqfeat::extras_by_walk = walk;
    std::cout << "info string relcost: " << positions.size() << " positions from " << file << ", best of " << passes
              << " passes, one thread" << (walk ? ", the extras by the walk" : "") << std::endl;
    const auto saved = sqfeat::cell_drop;
    const bool saved_any = sqfeat::cell_drop_any;
    sqfeat::cell_drop = {};
    sqfeat::cell_drop_any = false;
    sqfeat::cells_changed();
    double inputs = 0;
    std::uint64_t sum = 0;
    const double whole = best(all, inputs, sum);
    std::printf("relcost\twhole\ttscxpeagmk\t%.1f ns\t%.1f inputs a view\t%016llx\n", whole, inputs, static_cast<unsigned long long>(sum));
    if (split) {
        // Test 270: the whole set's time split: relation_pairs() alone (once a position), the rest the two views'
        // numbering and sort; the sort estimated by sorting each view's list reversed (a copy, its time less the copy's).
        double b = 1e300;
        sqfeat::RelationPairs pairs;
        for (int p = 0; p < passes; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const Position& pos : positions) sqfeat::relation_pairs(pos, all, pairs);
            const auto t1 = std::chrono::steady_clock::now();
            b = std::min(b, std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(positions.size()));
        }
        std::vector<std::uint32_t> lists;
        std::vector<int> ends;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            sqfeat::relation_pairs(positions[i], all, pairs);
            for (int c = 0; c < 2; ++c) {
                const int n = sqfeat::relations(positions[i], all, static_cast<Color>(c), flips[i][static_cast<std::size_t>(c)], out.data(), &pairs);
                lists.insert(lists.end(), out.begin(), out.begin() + n);
                std::reverse(lists.end() - n, lists.end());
                ends.push_back(static_cast<int>(lists.size()));
            }
        }
        std::vector<std::uint32_t> work(lists.size());
        double sorted = 1e300, copied = 1e300;
        for (int p = 0; p < passes; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            std::copy(lists.begin(), lists.end(), work.begin());
            const auto t1 = std::chrono::steady_clock::now();
            int from = 0;
            for (const int e : ends) {
                std::sort(work.begin() + from, work.begin() + e);
                from = e;
            }
            const auto t2 = std::chrono::steady_clock::now();
            copied = std::min(copied, std::chrono::duration<double, std::nano>(t1 - t0).count());
            sorted = std::min(sorted, std::chrono::duration<double, std::nano>(t2 - t1).count());
        }
#ifdef FUNCOMP_RELPROFILE
        {
            // Test 271: cycles a position by section, one pass of the whole set; a mark's own cost measured apart.
            static const char* names[24] = {"views: setup", "views: t s numbered", "views: x", "views: p", "views: e", "views: a",
                                            "views: g", "views: m", "views: k", "views: drop filter", "views: sort and copy", "",
                                            "pairs: main loop (t s, x's records)", "pairs: p", "pairs: g", "pairs: k",
                                            "pairs: attacks by type", "pairs: a (tactics)", "pairs: m (trapped)", "pairs: e (en prise)"};
            sqfeat::rel_profile = {};
            const std::uint64_t c0 = __rdtsc();
            for (std::size_t i = 0; i < positions.size(); ++i) {
                sqfeat::relation_pairs(positions[i], all, pairs);
                for (int c = 0; c < 2; ++c)
                    sqfeat::relations(positions[i], all, static_cast<Color>(c), flips[i][static_cast<std::size_t>(c)], out.data(), &pairs);
            }
            const std::uint64_t total = __rdtsc() - c0;
            std::uint64_t t = __rdtsc(), acc = 0;
            for (int k = 0; k < 1000000; ++k) {
                const std::uint64_t now = __rdtsc();
                acc += now - t;
                t = now;
            }
            const double per = static_cast<double>(positions.size());
            std::printf("relcost\tprofile\ttotal %.0f cycles a position (marks in it)\ta mark %.1f cycles\n", static_cast<double>(total) / per,
                        static_cast<double>(acc) / 1e6);
            for (int k = 0; k < 24; ++k)
                if (sqfeat::rel_profile[static_cast<std::size_t>(k)])
                    std::printf("relcost\tprofile\t%s\t%.0f cycles a position\t%.1f%%\n", names[k],
                                static_cast<double>(sqfeat::rel_profile[static_cast<std::size_t>(k)]) / per,
                                100.0 * static_cast<double>(sqfeat::rel_profile[static_cast<std::size_t>(k)]) / static_cast<double>(total));
        }
#endif
        std::printf("relcost\tsplit\trelation_pairs %.1f ns\tthe views %.1f ns\tthe sort about %.1f ns (reversed lists; copy %.1f)\t%llu\n", b,
                    whole - b, sorted / static_cast<double>(positions.size()), copied / static_cast<double>(positions.size()),
                    static_cast<unsigned long long>(work[work.size() / 2]));
    }
    {
        double i2 = 0;
        std::uint64_t s2 = 0;
        const double ts = best(TS | sqfeat::RelCentred, i2, s2);
        std::printf("relcost\tset\ttsc (from scratch; the engine keeps it by board with the change recorder when alone)\t%.1f ns\t%.1f inputs a view\n", ts, i2);
        const double ex = best(all & ~(TS | sqfeat::RelCentred), i2, s2);
        std::printf("relcost\tset\txpeagmk\t%.1f ns\t%.1f inputs a view\n", ex, i2);
    }
    for (const auto& f : families) {
        double ia = 0, il = 0;
        std::uint64_t sa = 0, sl = 0;
        const unsigned alone_bits = f.bit | ((f.bit & TS) ? sqfeat::RelCentred : 0u);
        const double alone = best(alone_bits, ia, sa);
        unsigned less = all & ~f.bit;
        if (!(less & TS)) less &= ~sqfeat::RelCentred;
        const double without = best(less, il, sl);
        std::printf("relcost\tfamily\t%s\talone %.1f ns (%.1f inputs a view)\tmarginal %.1f ns (%.1f%% of the whole)\n", f.name, alone, ia,
                    whole - without, 100.0 * (whole - without) / whole);
    }
    if (!drop.empty()) {
        std::string list = drop;
        std::replace(list.begin(), list.end(), '+', ',');
        std::stringstream vs(list);
        std::string t;
        int count = 0;
        while (std::getline(vs, t, ',')) {
            if (t.empty() || t == "none") continue;
            const int k = std::stoi(t);
            if (k < 0 || k >= sqfeat::RELATION_CELLS) continue;
            sqfeat::cell_drop[static_cast<std::size_t>(k)] = true;
            sqfeat::cell_drop_any = true;
            sqfeat::cells_changed();
            ++count;
        }
        double i2 = 0;
        std::uint64_t s2 = 0;
        const double filtered = best(all, i2, s2);
        std::printf("relcost\tfilter\t%d cells dropped by RelationDrop\t%.1f ns (%+.1f against the whole)\t%.1f inputs a view\n", count, filtered,
                    filtered - whole, i2);
    }
    sqfeat::cell_drop = saved;
    sqfeat::cell_drop_any = saved_any;
    sqfeat::cells_changed();
    sqfeat::extras_by_walk = false;
    std::fflush(stdout);
    std::cout << "info string relcost: done" << std::endl;
}
