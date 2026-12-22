// The comparing, kept apart from the page so it can be tested on its own.
export const distance=(a,b)=>{let s=0;for(let i=0;i<a.length;i++){const d=a[i]-b[i];s+=d*d}return Math.sqrt(s)};

export function rank(face,people,group="all"){
  return people.filter(p=>group==="all"||p.group===group)
    .map(p=>({person:p,distance:distance(face,p.face)})).sort((a,b)=>a.distance-b.distance);
}

// Limits set from the test photos: a star's own unseen photo is usually about 0.38 away, and the nearest stranger about 0.52.
const levels=[
  [.40,"Very close",n=>`You could pass for ${n}.`],
  [.47,"A strong likeness",n=>`You and ${n} look a lot alike.`],
  [.54,"Some likeness",n=>`There's a bit of ${n} about you.`],
  [.61,"A hint",n=>`There's a hint of ${n}, in the right light.`],
  [Infinity,"Not much alike",n=>`Nobody here looks much like you. ${n} came closest.`],
];
export function describe(distance,name){const [,short,long]=levels.find(l=>distance<l[0]); return name?long(name):short}
