import test from "node:test";
import assert from "node:assert/strict";
import { bendCurve } from "../frontend/js/lab/curve.js";
import { seriesFor } from "../frontend/js/lab/series.js";

test("a vertical stroke ends at its latest height without editing the original", () => {
  const old = [[0, 0]];
  assert.deepEqual(bendCurve(old, [[0, 1], [0, -2]], [0,0,40,1], [-1,1]), [[0,-1]]);
  assert.deepEqual(old, [[0,0]]);
});
test("backwards strokes interpolate and preserve untouched points", () => {
  assert.deepEqual(bendCurve([[4,1]], [[2,1],[0,0]], [0,0,40,1], [0,1]), [[0,0],[1,.5],[2,1],[4,1]]);
});
test("late metrics and missing observations keep their actual step", () => {
  const frames = [{step:0,marks:{loss:null,score:{a:0}}},{step:4,marks:{loss:2,score:{b:1}}}];
  const result = seriesFor(frames);
  assert.equal(seriesFor(frames), result);
  assert.deepEqual(result[0].lines[0].points, [[4,2]]);
  assert.deepEqual(result[1].lines, [{name:"a",points:[[0,0]]},{name:"b",points:[[4,1]]}]);
});

import { samples } from "../frontend/js/core/samples.js";
test("nearest observation includes all lines at the same fractional x", () => {
  const lookup = samples([{points:[[4,3],[0.25,1]]},{points:[[0.25,0],[2,null]]}]);
  assert.equal(lookup(-2).at,0.25);
  assert.equal(lookup(1).rows.length,2);
  assert.equal(lookup(3).at,4);
  assert.equal(lookup(9).at,4);
  assert.deepEqual(samples([])(1).rows,[]);
});

import { differences, namesForTabs, samePage } from "../frontend/js/core/experiments.js";
test("tab names do not collide when an experiment is removed", () => {
  assert.equal(namesForTabs([["A · 1"],["A · 3"]],"A"),"A · 2");
});
test("comparison includes zeros and both added and removed controls", () => {
  assert.deepEqual(differences({rate:0,depth:2,seed:1},{rate:0,seed:2,noise:0}),
    [["depth",2,"–"],["seed",1,2],["noise","–",0]]);
});
test("only compare settings on the same simulation", () => {
  const lab = new URL("https://example.org/lab.html?page=curves#one");
  assert.equal(samePage(lab,new URL("?page=curves&way=2#two",lab)),true);
  assert.equal(samePage(lab,new URL("?page=ants",lab)),false);
  assert.equal(samePage(lab,new URL("https://elsewhere.example/lab.html?page=curves")),false);
});

import { matchesExperiment } from "../frontend/js/core/search.js";
import { lab, simulate } from "../preview/regression.js";
test("search handles common optimizer names, spaces and punctuation",()=>{
  assert.ok(matchesExperiment("  ADAM descent ",["index.html","Optimization lab"]));
  assert.ok(matchesExperiment("KMeans",["clusters.html","Clustering"]));
  assert.ok(matchesExperiment("q learning",["maze.html","Q-learning and SARSA"]));
  assert.ok(!matchesExperiment("Adam",["maze.html","Q-learning and SARSA"]));
});
for (const {name} of lab.methods) {
  test(name+" converges on noiseless data and gives the same final result in comparison mode",()=>{
    const config = {method:name,rows:30,seed:1,noise:0,rate:0.055,steps:200};
    const result = simulate(config);
    assert.equal(result.frames.length,201);
    const last = result.frames.at(-1);
    assert.ok(last.marks["Mean squared error"] < 1e-6);
    assert.deepEqual(last.marks,simulate({...config,last:true}).frames[0].marks);
    assert.deepEqual(result, simulate(config));
  });
}
