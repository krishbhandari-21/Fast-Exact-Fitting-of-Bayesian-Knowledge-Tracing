// Exact grid-search fitting of Bayesian Knowledge Tracing (BKT).
// Build: g++ -O2 -std=c++17 bkt.cpp -o bkt   Run: ./bkt data/builder_train.csv data/builder_test.csv
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
struct P { double L0, T, G, S; };
using Seq = vector<char>;
using Data = map<int, vector<Seq>>;   // skill -> one sequence per student

// Data format: 3 lines per student (length, skill ids, 0/1 answers)
Data load(const char* path) {
  ifstream f(path); Data d; string n, q, a, x;
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  while (getline(f, n) && getline(f, q) && getline(f, a)) {
    stringstream qs(q), as(a); map<int, Seq> s;
    while (getline(qs, x, ',')) {
      if (x.empty() || x == "\r") continue;
      int k = stoi(x); string y; getline(as, y, ','); s[k].push_back(stoi(y) != 0);
    }
    for (auto& [k, v] : s) d[k].push_back(v);
  }
  return d;
}

// One forward step: P(answer) and the updated mastery probability
inline double step(double& L, int c, const P& p) {
  double a = L * (1 - p.S), b = (1 - L) * p.G;
  double pr = c ? a + b : 1 - a - b;
  double post = (c ? a : L * p.S) / pr;
  L = post + (1 - post) * p.T;
  return pr;
}
double forwardLL(const Seq& s, const P& p) {        // O(n)
  double L = p.L0, ll = 0;
  for (char c : s) ll += log(step(L, c, p));
  return ll;
}
double bruteLL(const Seq& s, const P& p) {          // O(n 2^n)
  int n = s.size(); double total = 0;
  for (long m = 0; m < (1L << n); m++) {
    double pr = 1; int prev = 0;
    for (int t = 0; t < n; t++) {
      int z = (m >> t) & 1;
      pr *= t == 0 ? (z ? p.L0 : 1 - p.L0) : prev ? (z ? 1 : 0) : (z ? p.T : 1 - p.T);
      double pc = z ? 1 - p.S : p.G;
      pr *= s[t] ? pc : 1 - pc; prev = z;
    }
    total += pr;
  }
  return log(total);
}

struct Node { int parent, c, count; };
vector<Node> buildTrie(const vector<Seq>& seqs) {   // O(N)
  vector<Node> t{{-1, 0, 0}}; vector<array<int, 2>> kid{{0, 0}};
  for (auto& s : seqs) {
    int u = 0;
    for (char c : s) {
      if (!kid[u][c]) { kid[u][c] = t.size(); t.push_back({u, c, 0}); kid.push_back({0, 0}); }
      u = kid[u][c]; t[u].count++;
    }
  }
  return t;
}
// Order nodes by decreasing count (a parent's count >= child's; stable keeps parents first)
vector<Node> byWeight(const vector<Node>& t) {
  vector<int> o(t.size()), pos(t.size());
  iota(o.begin(), o.end(), 0);
  stable_sort(o.begin() + 1, o.end(), [&](int a, int b) { return t[a].count > t[b].count; });
  for (size_t i = 0; i < o.size(); i++) pos[o[i]] = i;
  vector<Node> r;
  for (int u : o) r.push_back({u ? pos[t[u].parent] : -1, t[u].c, t[u].count});
  return r;
}

int main(int argc, char** argv) {
  if (argc < 3) { puts("usage: bkt train.csv test.csv"); return 1; }
  Data train = load(argv[1]), test = load(argv[2]);
  vector<P> grid;
  for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++)
    for (int g = 1; g <= 6; g++) for (int s = 1; s <= 6; s++)
      grid.push_back({.05 + .1 * i, .02 + .05 * j, .05 * g, .05 * s});

  auto now = [] { return chrono::steady_clock::now(); };
  map<int, P> best[3]; double secs[3] = {0, 0, 0}, total[3] = {0, 0, 0};
  long long updates[3] = {0, 0, 0}, N = 0, M = 0, nseq = 0;
  for (auto& [k, seqs] : train) {
    long long n = 0; for (auto& s : seqs) n += s.size();
    N += n; nseq += seqs.size();
    for (int alg = 0; alg < 3; alg++) {   // 0 forward, 1 trie, 2 trie + pruning
      auto t0 = now();
      vector<Node> t;
      if (alg) t = buildTrie(seqs);
      if (alg == 2) t = byWeight(t);
      if (alg == 1) M += t.size() - 1;
      vector<double> L(t.size());
      double bestLL = -INFINITY; P arg = grid[0];
      for (auto& p : grid) {
        double ll = 0;
        if (alg == 0) {
          for (auto& s : seqs) ll += forwardLL(s, p);
          updates[0] += n;
        } else {
          L[0] = p.L0;
          for (size_t u = 1; u < t.size(); u++) {
            double m = L[t[u].parent];
            ll += t[u].count * log(step(m, t[u].c, p));
            L[u] = m; updates[alg]++;
            if (alg == 2 && ll <= bestLL) break;   // cannot beat the best
          }
        }
        if (ll > bestLL) { bestLL = ll; arg = p; }
      }
      best[alg][k] = arg; total[alg] += bestLL;
      secs[alg] += chrono::duration<double>(now() - t0).count();
    }
  }
  printf("skills=%zu sequences=%lld N=%lld M=%lld grid=%zu\n", train.size(), nseq, N, M, grid.size());
  const char* name[3] = {"forward", "trie", "trie+prune"};
  for (int a = 0; a < 3; a++)
    printf("%-10s updates=%lld time=%.2fs LL=%.6f\n", name[a], updates[a], secs[a], total[a]);
  int diff = 0;
  for (auto& [k, p] : best[0]) for (int a = 1; a < 3; a++) {
    P q = best[a][k];
    if (p.L0 != q.L0 || p.T != q.T || p.G != q.G || p.S != q.S) {
      double x = 0, y = 0; for (auto& s : train[k]) { x += forwardLL(s, p); y += forwardLL(s, q); }
      diff++; printf("differs skill=%d alg=%d gap=%g\n", k, a, x - y);
    }
  }
  printf("parameter mismatches=%d\n", diff);

  // Brute force vs forward
  P p{.3, .1, .2, .1};
  for (int n : {8, 12, 16, 20, 24}) {
    Seq s; for (int i = 0; i < n; i++) s.push_back((i * 7 % 3) != 0);
    auto t0 = now(); double b = bruteLL(s, p); auto t1 = now();
    double f = 0; for (int r = 0; r < 100000; r++) { s[0] ^= 0; f = forwardLL(s, p); } auto t2 = now();
    printf("n=%d brute=%.6fs forward=%.3gus diff=%.2g\n", n, chrono::duration<double>(t1 - t0).count(),
           chrono::duration<double>(t2 - t1).count() * 10, fabs(b - f));
  }

  // Held-out next-answer prediction: BKT vs per-skill mean
  vector<pair<double, int>> bkt, base; double nll = 0, nllb = 0; int skipped = 0;
  for (auto& [k, seqs] : test) {
    if (!train.count(k)) { for (auto& s : seqs) skipped += s.size(); continue; }
    double c = 0, n = 0; for (auto& s : train[k]) for (char x : s) { c += x; n++; }
    double mean = (c + 1) / (n + 2); P q = best[0][k];
    for (auto& s : seqs) {
      double L = q.L0;
      for (char x : s) {
        double pc = L * (1 - q.S) + (1 - L) * q.G;
        bkt.push_back({pc, x}); base.push_back({mean, x});
        nll -= log(x ? pc : 1 - pc); nllb -= log(x ? mean : 1 - mean);
        step(L, x, q);
      }
    }
  }
  auto auc = [](vector<pair<double, int>> v) {
    sort(v.begin(), v.end()); double pos = 0, neg = 0, sum = 0;
    for (size_t i = 0; i < v.size();) {
      size_t j = i; double pp = 0, nn = 0;
      while (j < v.size() && v[j].first == v[i].first) { v[j].second ? pp++ : nn++; j++; }
      sum += pp * (neg + nn / 2); pos += pp; neg += nn; i = j;
    }
    return sum / (pos * neg);
  };
  printf("test n=%zu skipped=%d BKT auc=%.4f ll=%.4f | mean auc=%.4f ll=%.4f\n",
         bkt.size(), skipped, auc(bkt), nll / bkt.size(), auc(base), nllb / base.size());
}
