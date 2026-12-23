#include "score.hpp"
#include <cassert>
#include <iostream>
int main() {
    recall::Score s;
    const std::vector<int> answer{2,0,1};
    float a[]={10000,10000,10000}, b[]={-1000,0,0}, c[]={0,0,-INFINITY};
    assert(s.observe(a,3,answer,0)==2);
    assert(s.observe(b,3,answer,1)==0);
    assert(s.observe(c,3,answer,2)==1);
    assert(std::abs(s.nll[0]-std::log(3.0))<1e-12);
    assert(std::abs(s.nll[1]-1000-std::log(2.0))<1e-12);
    assert(std::abs(s.nll[2]-std::log(2.0))<1e-12);
    assert(s.ranks==std::vector<int>({3,3,2}));
    try { s.observe(a,3,answer,0); return 1; } catch(const std::runtime_error &) {}
    std::cout<<"PASS teacher scoring\n";
}
