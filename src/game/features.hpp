#pragma once
#include "state.hpp"
namespace pencil {
struct Features {
    float nodes[25][24]{}, actions[60][12]{}, global[10]{};
    int adjacent[60][2]{}, distance[26][26]{};
    bool active[26]{};
    float links[25][25][3]{};
    Features(const Geometry &g, State s) {
        Topology t(g, s.mask);
        int activeboxes = g.boxes - g.completed(s.mask), safe = 0, capture = 0, chains = 0, loops = 0;
        for (auto &c : t.components) {
            chains += c.chain;
            loops += c.loop;
        }
        for (int b = 0; b < 25; b++) {
            active[b] = t.degree[b] > 0;
            int k = 0;
            for (int e : g.sides[b])
                nodes[b][k++] = (s.mask >> e) & 1;
            nodes[b][4 + t.degree[b]] = 1;
            nodes[b][9 + t.internal[b]] = 1;
            nodes[b][14 + std::min(2, t.boundary[b])] = 1;
            if (t.component[b] >= 0) {
                auto &c = t.components[t.component[b]];
                nodes[b][17] = c.nodes.size() / 25.f;
                nodes[b][18] = c.links / 40.f;
                nodes[b][19] = c.ports / 20.f;
                nodes[b][20] = c.open / 25.f;
                nodes[b][21] = c.chain;
                nodes[b][22] = c.loop;
            }
            nodes[b][23] = active[b];
        }
        for (int e = 0; e < 60; e++) {
            auto [a, b] = g.adjacent[e];
            adjacent[e][0] = a;
            adjacent[e][1] = b;
            int q = g.gain(s.mask, e), third = g.thirds(s.mask, e);
            bool legal = !(s.mask >> e & 1), bridge = t.bridge(a, b);
            actions[e][0] = legal;
            actions[e][1] = b < 0;
            actions[e][2 + q] = 1;
            actions[e][5 + third] = 1;
            actions[e][8] = bridge;
            actions[e][9] = std::min(t.degree[a], b < 0 ? t.degree[a] : t.degree[b]) / 4.f;
            actions[e][10] = std::max(t.degree[a], b < 0 ? t.degree[a] : t.degree[b]) / 4.f;
            actions[e][11] = t.component[a] < 0 ? 0 : t.components[t.component[a]].nodes.size() / 25.f;
            safe += legal && !q && !third;
            capture += legal && q;
            if (legal && b >= 0) {
                links[a][b][e < g.horiz ? 0 : 1] = 1;
                links[b][a][e < g.horiz ? 0 : 1] = 1;
                links[a][b][2] = links[b][a][2] = bridge;
            }
        }
        global[0] = s.own / 25.f;
        global[1] = s.other / 25.f;
        global[2] = (13 - s.own) / 13.f;
        global[3] = activeboxes / 25.f;
        global[4] = (60 - pc(s.mask)) / 60.f;
        global[5] = safe / 60.f;
        global[6] = capture / 60.f;
        global[7] = t.components.size() / 25.f;
        global[8] = chains / 25.f;
        global[9] = loops / 25.f;
        active[25] = true;
        for (int i = 0; i < 26; i++)
            for (int j = 0; j < 26; j++)
                distance[i][j] = i == 25 || j == 25       ? 8
                                 : t.distance[i][j] == 99 ? 7
                                                          : std::min(6, t.distance[i][j]);
    }
};
} // namespace pencil
