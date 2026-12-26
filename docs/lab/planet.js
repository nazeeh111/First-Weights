// A four-dimensional chart for the Vela vocabulary. Only the choice of
// palette changes between prompts or steps. Geometry and light stay fixed.
// Index order is the public lesson's order: sky, ocean, grass, snow.
export const pigments=['#51adff','#7bdb78','#fd655a','#ffcf50','#f1f6ff','#171728','#ff91c2','#bd80ff','#ff9640']
const light=0xffefd2, deep=0x14152e
const width=432,height=176

function mix(a,b,t){
  const s=1-t
  return (Math.round((a>>16)*s+(b>>16)*t)<<16)|
    (Math.round(((a>>8)&255)*s+((b>>8)&255)*t)<<8)|
    Math.round((a&255)*s+(b&255)*t)
}

function tint(label){
  return pigments[label]?Number.parseInt(pigments[label].slice(1),16):0x868d9d
}

function hash(x,y){
  let i=Math.imul(x,1597334677)^Math.imul(y,3812015801)
  i=Math.imul(i^(i>>>16),0x7feb352d)
  return ((i^(i>>>15))>>>0)/4294967296
}

export function planetPixels(labels){
  const [sky,sea,grass,snow]=labels.map(tint)
  const pixels=new Uint32Array(width*height)
  function point(x,y,c){
    if(x>=0&&x<width&&y>=0&&y<height)pixels[Math.floor(y)*width+Math.floor(x)]=c
  }
  function bar(x,y,l,c){
    for(let i=0;i<l;i++)point(x+i,y,c)
  }
  function disk(x,y,r,c){
    for(let k=-r;k<=r;k++){
      const w=Math.round(Math.sqrt(r*r-k*k))
      bar(x-w,y+k,1+2*w,c)
    }
  }
  function glint(x,y,s,c){
    for(let i=1;i<=s;i++){
      point(x+i,y,c);point(x-i,y,c);point(x,y-i,c);point(x,y+i,c)
    }
    point(x,y,0xffffff)
  }
  const horizon=110
  const glow=mix(light,sky,.32)
  for(let y=0;y<horizon;y++){
    const band=Math.floor(y/7)/14
    const tone=band<.46?mix(sky,0x24225b,(.46-band)*1.13):mix(sky,glow,(band-.46)*1.8)
    bar(0,y,width,tone)
  }
  for(let i=0;i<100;i++){
    const x=hash(i,18)*width,y=hash(i,12)*64
    if(i%16===0)glint(x,y,i%32?1:2,mix(sky,0xffffff,.84))
    else point(x,y,mix(sky,0xffffff,.65))
  }
  // Late crescent and a broad, tilted set of rings.
  const cx=114,cy=47,r=34
  for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++){
    const d=x*x+y*y
    if(d>r*r)continue
    const shade=Math.sqrt(1-d/(r*r))
    const stripe=Math.floor((y+x*.25+66+3*shade)/4)
    const color=mix(0xffbd78,0xfff0c8,.4+hash(8,stripe)*.6)
    const t=Math.max(0,Math.min(1,(x*.72/r-y*.64/r-shade*.2+.12)*3))
    const c=d>(r-1.4)**2?light:mix(mix(sky,0xc29ee8,.49),color,Math.round(t*4)/4)
    point(cx+x,cy+y,c)
  }
  for(let x=-64;x<=64;x++)for(let y=-34;y<=34;y++){
    const v=y+x*.34, k=Math.sqrt(x*x+v*v*29)
    if(k<44||k>63||k>55&&k<58||v<0&&x*x+y*y<r*r)continue
    const c=k<49?0xfff6d3:k<56?0xffbc82:mix(sky,light,.81)
    point(cx+x,cy+y,c)
  }
  disk(356,27,7,0xffebca)
  disk(357,25,5,0xffbd95)
  // Broken cloud banks share the sky palette.
  function clouds(left,level,size,seed){
    const shadow=mix(sky,light,.42), body=mix(sky,light,.69)
    for(let j=0;j<16;j++){
      const x=left+Math.floor(hash(j,seed)*size)
      const r=1+Math.floor(hash(seed,j)*size*.09)
      disk(x,level-r,r,body)
      disk(x-2,level-r+2,r,shadow)
      bar(x,level-2*r,4,0xffedd2)
    }
    for(let y=0;y<3;y++)bar(left-5-y*5,level-1+y,size+6+5*y,y===2?body:shadow)
    bar(left-13,level+5,size*.65,body)
    bar(left+size*.65,level+4,size*.4,body)
  }
  clouds(-20,44,73,53)
  clouds(47,76,110,12)
  clouds(131,64,76,55)
  clouds(214,32,47,3)
  clouds(330,64,73,106)
  clouds(386,58,75,39)
  // Glacier. Light falls from the right. Screen coordinates are identical
  // in every view, so changing one answer repaints its own material.
  const rock=mix(0x2f365d,sky,.21)
  function summit(cx,peak,span,cap,fade,seed){
    for(let x=Math.max(cx-span,0);x<Math.min(cx+span,width);x++){
      const d=(x-cx)/span
      const edge=Math.abs(d)*(horizon+13-peak)
      const top=peak+Math.round(edge+2*Math.sin(x*.56)+3*Math.sin(x*.16)+2*hash(x,seed))
      for(let y=top;y<horizon;y++){
        const dx=x-cx-.32*(y-peak)
        const ridge=Math.sin((dx-.42*(y-peak))*.3)+Math.cos((x+y*.22)*.51)+hash(x,y)
        const lit=dx>Math.sin(y*.52)*2+4*Math.sin(y*.16)+ridge
        const seam=Math.sin((x+Math.sign(dx)*.7*y)*.4)+hash(x,y)*.68
        const ice=y<peak+cap+ridge*3+9*seam+Math.abs(d)*6
        const base=ice?snow:rock
        const color=lit?mix(base,0xffdbad,ice?.06:.26):mix(base,deep,ice?.42:.31)
        const line=seam<-.56?mix(color,deep,.26):seam>1.32?mix(color,light,.16):color
        point(x,y,mix(line,glow,fade+Math.floor(Math.max(0,y-92)/5)*.08))
      }
    }
  }
  for(const [j,x] of [0,44,124,176,245,356,400,430].entries())summit(x,71+Math.floor(18*hash(j,25)),59,12,.4,j)
  summit(222,62,63,17,.23,94)
  summit(332,50,76,26,.15,73)
  summit(271,21,91,35,.03,76)
  // A river inlet at the foot of the mountain reflects the measured sky.
  const waterLight=mix(sea,0xfffde0,.42)
  for(let y=horizon;y<height;y++)for(let x=0;x<width;x++){
    const v=(y-horizon)/(height-horizon),length=2+Math.floor(v*10)
    const k=hash(Math.floor((x+hash(y,17)*15)/length),y)
    const mirror=Math.abs(x-cx+hash(y,7)*22-9)<(1-v)*25
    const tone=mix(sea,deep,Math.floor(v*6)*.1)
    const image=pixels[(horizon-1-(y-horizon))*width+x]
    let c=mix(tone,image,.17)
    if(k>.93||mirror&&k>.42)c=mirror?mix(tone,light,.8):waterLight
    else if(k<.15)c=mix(c,deep,.25)
    point(x,y,c)
  }
  bar(0,110,width,waterLight)
  function pine(x,base,h,color){
    for(let j=0;j<h;j++){
      const span=Math.floor((.5+hash(j,x)*.5)*j*.25)
      bar(x-span,base-h+j,2*span+1,color)
    }
    bar(x-1,base,2,color)
  }
  // Distant tree line, near cliff and meadow.
  for(let x=0;x<width;x++){
    const slope=x<152?Math.max(0,120-x)*.14:Math.max(0,x-230)*.071
    const line=Math.floor(111-slope+1.8*Math.sin(x*.09))
    if(slope>0)for(let y=line;y<=112+Math.floor(slope*.38);y++)point(x,y,mix(rock,sky,.21))
    if(slope>0&&hash(x,7)>.35)pine(x,line+1,1+Math.floor(hash(x,3)*slope*.72),mix(rock,sky,.19))
  }
  const bank=x=>Math.floor(156+6*Math.sin((x-39)/43)-.058*x+3*Math.sin(x*.044))
  const leaf=mix(grass,deep,.28), shade=mix(grass,deep,.68)
  for(let x=0;x<width;x++){
    const edge=bank(x)
    for(let y=edge;y<height;y++){
      const k=hash(x>>1,y)
      const trench=y>edge+11+6*Math.sin(x*.034)
      let c=trench?(k>.6?leaf:shade):(k>.46?grass:leaf)
      if(y<edge+3)c=mix(grass,light,.24)
      point(x,y,c)
    }
    if(hash(x,31)>.26)for(let j=0;j<hash(x,42)*6;j++)point(x+j*.4,edge-j,grass)
  }
  for(let i=0;i<28;i++){
    const x=Math.floor(hash(i,61)*76),h=10+Math.floor(hash(i,41)*58*(1-x/81))
    pine(x,bank(x)+2,h,mix(shade,deep,.4))
  }
  for(let i=0;i<23;i++){
    const x=382+Math.floor(hash(i,95)*52)
    pine(x,bank(x),8+Math.floor(hash(i,11)*48*(x-372)/60),mix(deep,leaf,.23))
  }
  for(let i=0;i<270;i++){
    const x=Math.floor(hash(i,73)*width), y=bank(x)+2+Math.floor(hash(i,44)*26)
    const c=i%9?mix(grass,light,.25):i%2?0xffbf64:0xffdcec
    bar(x,y,1+i%3,c)
    if(i%9===0)point(x+1,y-1,0xfff4c9)
  }
  // Observatory at the shore, a fixed reference for the changing answers.
  const x=330,y=bank(x)-2
  disk(x,y-12,13,0x303348)
  disk(x+2,y-13,11,0xe5d8be)
  for(let j=0;j<=10;j++)bar(x-14,y-j,29,j>8?0x393247:0x6a5363)
  for(let j=0;j<10;j++)bar(x+3,y-j,12,0xffb979)
  for(let j=0;j<4;j++)bar(x-10+j*4,y-6,2,0xffdf7c)
  for(let j=0;j<13;j++)bar(x-j/2,y-24+j,4,0x564e61)
  for(let j=0;j<18;j++){
    for(let k=0;k<4;k++)point(x-3-j,y-20-j*.6+k,j===17?0xffae6a:0x282a46)
  }
  return {pixels,width,height}
}

export function drawPlanet(canvas,labels,description){
  canvas.setAttribute('aria-label',description)
  if(canvas.dataset.colors===labels.join(','))return
  const context=canvas.getContext('2d')
  if(!context)return
  canvas.dataset.colors=labels.join(',')
  canvas.width=width
  canvas.height=height
  const {pixels}=planetPixels(labels)
  const frame=context.createImageData(width,height)
  pixels.forEach((v,i)=>{
    frame.data[4*i]=v>>16
    frame.data[4*i+1]=(v>>8)&255
    frame.data[4*i+2]=v&255
    frame.data[4*i+3]=255
  })
  context.putImageData(frame,0,0)
}
