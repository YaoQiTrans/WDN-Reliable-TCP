// Exact fixed-budget maximum coverage. A tree groups hydraulically similar sites.
// Replacing a group by the union of every pair covered below it gives an upper bound.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#define EXPORT extern "C" __declspec(dllexport)
static inline int count_bits(uint64_t v) { return int(__popcnt64(v)); }
#else
#define EXPORT extern "C"
static inline int count_bits(uint64_t v) { return __builtin_popcountll(v); }
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Mask = std::vector<uint64_t>;
constexpr int max_budget = 8;

struct Group {
    Mask covered;
    int left = -1, right = -1, leaves = 1, representative = -1;
    int largest_single = 0, total = 0;
};
struct Part { int node, quota; };
struct State {
    std::array<Part,max_budget> parts{};
    int count = 0, bound = 0, depth = 0;
    bool operator<(const State& s) const {
        return bound == s.bound ? depth < s.depth : bound < s.bound;
    }
};

int union_size(const Mask& a, const Mask& b) {
    int n = 0;
    for (size_t i=0; i<a.size(); ++i) n += count_bits(a[i] | b[i]);
    return n;
}
void include(Mask& a, const Mask& b) {
    for (size_t i=0; i<a.size(); ++i) a[i] |= b[i];
}
}

EXPORT int pair_search(const double* columns, int events, int sites, int budget, double delta,
                       const int* merges, double seconds, int* answer, double* result) {
    try {
        if (budget<1 || budget>max_budget || budget>sites) return -1;
        const size_t pairs = size_t(events)*(events-1)/2;
        if (pairs > std::numeric_limits<int>::max()) return -1;
        const size_t words = (pairs+63)/64;
        const auto begin = Clock::now();
        std::vector<Group> groups(2*sites-1);
        for (int s=0;s<sites;++s) {
            auto& g=groups[s];
            g.covered.assign(words,0);
            g.representative=s;
            const double* a=columns+size_t(s)*events;
            uint64_t word=0;
            size_t k=0;
            for (int i=1;i<events;++i) for (int j=0;j<i;++j,++k) {
                if (std::abs(a[i]-a[j])>delta) word |= uint64_t(1)<<(k%64);
                if (k%64==63) { g.covered[k/64]=word; word=0; }
            }
            if (k%64) g.covered[k/64]=word;
            for (auto w:g.covered) g.total+=count_bits(w);
            g.largest_single=g.total;
        }
        for (int s=sites;s<2*sites-1;++s) {
            auto& g=groups[s];
            g.left=merges[2*(s-sites)]; g.right=merges[2*(s-sites)+1];
            const auto& a=groups[g.left]; const auto& b=groups[g.right];
            const auto& best=a.largest_single>=b.largest_single?a:b;
            g.representative=best.representative; g.largest_single=best.largest_single;
            g.leaves=a.leaves+b.leaves;
            g.covered=a.covered; include(g.covered,b.covered);
            for (auto w:g.covered) g.total+=count_bits(w);
        }
        const int root=2*sites-2;
        std::vector<int> chosen;
        Mask base(words,0);
        int incumbent=0;
        // A greedy start followed by exact best one-site exchanges.
        for (int k=0;k<budget;++k) {
            int best=-1, value=-1;
            for (int s=0;s<sites;++s) {
                if (std::find(chosen.begin(),chosen.end(),s)!=chosen.end()) continue;
                int score=union_size(base,groups[s].covered);
                if (score>value) { value=score; best=s; }
            }
            chosen.push_back(best); include(base,groups[best].covered); incumbent=value;
        }
        bool improved=true;
        while (improved) {
            improved=false;
            for(int k=0;k<budget;++k) {
                std::fill(base.begin(),base.end(),0);
                for(int j=0;j<budget;++j) if (j!=k) include(base,groups[chosen[j]].covered);
                int best=chosen[k];
                for(int s=0;s<sites;++s) {
                    if (std::find(chosen.begin(),chosen.end(),s)!=chosen.end()) continue;
                    int score=union_size(base,groups[s].covered);
                    if(score>incumbent){best=s;incumbent=score;improved=true;}
                }
                chosen[k]=best;
            }
        }
        auto start=Clock::now();
        std::priority_queue<State> frontier;
        State initial; initial.parts[0]={root,budget}; initial.count=1;
        initial.bound=groups[root].total; frontier.push(initial);
        long long visited=0;
        while(!frontier.empty() && frontier.top().bound>incumbent) {
            if(std::chrono::duration<double>(Clock::now()-start).count()>=seconds) break;
            State parent=frontier.top(); frontier.pop(); ++visited;
            int split=-1, uncertainty=-1;
            for(int i=0;i<parent.count;++i) {
                auto part=parent.parts[i]; const auto& g=groups[part.node];
                // If one site attains the union, any remaining quota can be filled freely.
                if(part.quota==g.leaves || g.total==g.largest_single) continue;
                int loss=g.total-g.largest_single;
                if(loss>uncertainty) { split=i; uncertainty=loss; }
            }
            if(split<0) {
                chosen.clear();
                for(int i=0;i<parent.count;++i) {
                    auto part=parent.parts[i]; const auto& g=groups[part.node];
                    chosen.push_back(g.representative);
                    int left=part.quota-1;
                    std::vector<int> stack{part.node};
                    while(left>0) {
                        int id=stack.back(); stack.pop_back();
                        if(id<sites) {if(id!=g.representative){chosen.push_back(id);--left;}}
                        else {stack.push_back(groups[id].left);stack.push_back(groups[id].right);}
                    }
                }
                incumbent=parent.bound; continue;
            }
            const auto part=parent.parts[split]; const auto& g=groups[part.node];
            const auto& a=groups[g.left]; const auto& b=groups[g.right];
            std::fill(base.begin(),base.end(),0);
            for(int j=0;j<parent.count;++j)
                if(j!=split) include(base,groups[parent.parts[j].node].covered);
            for(int k=std::max(0,part.quota-b.leaves);k<=std::min(part.quota,a.leaves);++k) {
                int m=part.quota-k;
                State child=parent; child.depth++;
                child.parts[split]=child.parts[--child.count];
                if(k) child.parts[child.count++]={g.left,k};
                if(m) child.parts[child.count++]={g.right,m};
                if(!k || !m) child.bound=union_size(base,k?a.covered:b.covered);
                if(child.bound>incumbent) frontier.push(child);
            }
        }
        std::copy(chosen.begin(),chosen.end(),answer);
        result[0]=incumbent;
        result[1]=frontier.empty()?incumbent:std::max(incumbent,frontier.top().bound);
        result[2]=std::chrono::duration<double>(start-begin).count();
        result[3]=std::chrono::duration<double>(Clock::now()-start).count();
        result[4]=double(visited);
        return 0;
    } catch(const std::exception&) { return -2; }
}
