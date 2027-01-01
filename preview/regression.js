// A self-contained numeric example for previewing the shared front end offline.
const dial = (name,label,value,low,high,whole=false) => ({name,label,value,low,high,whole});
export const lab = {
  title:"Linear regression", about:"Fit a straight line to noisy observations. Change one control and compare the training paths.",
  clicks:"Click to add or remove a point", table:"",
  methods:[
    {name:"gd",label:"Gradient descent",about:"Use the mean gradient of all observations.",settings:[]},
    {name:"momentum",label:"Momentum",about:"Carry a fraction of the last update into the next step.",settings:[dial("beta","Momentum",0.85,0,0.98)]},
    {name:"adam",label:"Adam",about:"Scale each update using its first and second moments.",settings:[]}
  ],
  settings:[dial("rate","Learning rate",0.055,0.001,0.22),dial("steps","Steps",80,5,200,true),
    dial("noise","Noise",0.4,0,1.2),dial("rows","Points",34,5,90,true),dial("seed","Seed",3,0,99,true)],
  examples:[
    {label:"Slow convergence",method:"gd",text:"Play the run. A small learning rate leaves the fit far from the target.",settings:{rate:0.005}},
    {label:"Overshoot",method:"momentum",text:"Momentum carries the fit past the minimum. Watch the loss oscillate.",settings:{beta:0.95,rate:0.14}},
    {label:"Noise-free fit",method:"adam",text:"Compare the learned slope with 0.85.",settings:{noise:0,steps:160}}
  ]
};

export function simulate({method,rate,steps,noise,rows,seed,added=[],beta=0.85,last=false}) {
  let state = seed+1;
  function random() {
    state = (Math.imul(1664525,state)+1013904223)>>>0;
    return state/4294967296;
  }
  const target = x => 0.85*x+0.32;
  const data = Array.from({length:rows},(_,i)=>{
    const x = -1.8+3.6*i/(rows-1);
    return [x,target(x)+noise*(random()+random()-1)];
  }).concat(added);
  const layers = [{kind:"dots",color:1,at:data},{kind:"lines",color:"soft",dash:true,paths:[[[-2,target(-2)],[2,target(2)]]]}];
  const frames = [], weights = [-0.6,-0.5], m=[0,0], v=[0,0];
  const fmt = x => x.toFixed(4);
  for(let step=0;step<=steps;step++){
    const [w,b] = weights;
    let loss=0;
    const gradient = [0,0];
    for(const [x,y] of data){
      const r = w*x+b-y;
      loss += r*r/data.length;
      gradient[0] += 2*x*r/data.length;
      gradient[1] += 2*r/data.length;
    }
    if(!last || step===steps){
      const idx=layers.push({kind:"lines",width:2.5,color:0,paths:[[[-2,b-2*w],[2,b+2*w]]]})-1;
      frames.push({step,box:[-2,-2.6,2,2.6],layers:[1,idx,0],
        say:`ŷ = ${fmt(w)}x ${b<0?"−":"+"} ${fmt(Math.abs(b))}`,
        scores:[[fmt(loss),"Mean squared error"],[step,"Step"]],
        marks:{"Mean squared error":loss,"Parameters":{Slope:w,Intercept:b}},
        facts:[["Observations",data.length],["Slope",fmt(w)],["Intercept",fmt(b)],["∂L/∂w",fmt(gradient[0])],["∂L/∂b",fmt(gradient[1])],["Learning rate",rate]]});
    }
    for(const [i,g] of gradient.entries()){
      let delta=g;
      if(method==="momentum") delta=m[i]=beta*m[i]+g;
      if(method==="adam"){
        m[i]=0.9*m[i]+0.1*g;
        v[i]=0.999*v[i]+0.001*g*g;
        delta=(m[i]/(1-0.9**(step+1)))/(Math.sqrt(v[i]/(1-0.999**(step+1)))+1e-8);
      }
      weights[i]-=rate*delta;
    }
  }
  return {layers,frames,equal:false,rules:true};
}
