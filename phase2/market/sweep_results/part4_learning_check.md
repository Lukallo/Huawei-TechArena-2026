# Part 4 learning check (seeds 0-2, 1500 users / 600 items / 1000 requests, 23 worlds; rule in SWEEP_PREREG.md part 4)

```
learner: median diff -0.0020, worst -0.0105 (h3_bots), best +0.0011 (kuai_weak); significant wins: none; (world,seed) runs that switched arm in r3-4: 14/69; RULE FAIL
learner_n10: median diff -0.0026, worst -0.0144 (v3_typed), best +0.0011 (kuai_weak); significant wins: none; (world,seed) runs that switched arm in r3-4: 16/69; RULE FAIL
learner2_mnl: median diff -0.0006, worst -0.0093 (v3_typed), best +0.0030 (h2_twin); significant wins: ['h2_clones +0.001', 'h2_twin +0.003']; (world,seed) runs that switched arm in r3-4: 2/69; RULE FAIL
learner2_rec: median diff -0.0026, worst -0.0067 (popbias), best +0.0004 (h2_twin); significant wins: none; (world,seed) runs that switched arm in r3-4: 8/69; RULE FAIL
mean share over worlds/seeds: [('laneA_mask', 0.3829572463768116), ('learner', 0.3801351449275362), ('learner2_mnl', 0.38202971014492754), ('learner2_rec', 0.37983224637681157), ('learner_n10', 0.3782076086956522)]
```
