#include "audit.hpp"
#include <cassert>
#include <limits>
#include <iostream>

int main() {
    Audit a;
    a.width=3;
    float x[]={1,2,3}, y[]={1,2,3.01f}, z[]={100,2,3};
    auto baseline=[&] {
        a.begin(0,3);
        for(int i=0;i<3;i++) a.observe(x);
        a.finish({2,2},99);
    };
    baseline();
    a.begin(1,3);
    for(int i=0;i<3;i++) a.observe(x);
    auto r=a.finish({2,2},99);
    assert(r["max_abs"]==0 && r["first_logit"]==-1 && r["first_token"]==-1);
    baseline();
    a.begin(1,3);
    a.observe(y);a.observe(z);a.observe(z);
    r=a.finish({2,0},99);
    assert(r["first_logit"]==0 && r["first_token"]==1 && r["compared"]==2);
    baseline();
    a.begin(1,3);
    a.observe(x);a.observe(z);a.observe(z);
    r=a.finish({2,2},0);
    assert(r["first_logit"]==1 && r["first_token"]==2);
    baseline();
    a.begin(1,3);
    a.observe(y);a.observe(z);a.observe(z);
    r=a.finish({1,1,1},-1);
    assert(r["compared"]==1 && r["max_abs"]<0.02);
    a.begin(0,1);
    x[0]=std::numeric_limits<float>::quiet_NaN();
    try { a.observe(x); return 1; } catch (const std::runtime_error &) {}
    std::cout<<"PASS audit C++\n";
}
