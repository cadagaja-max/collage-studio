/* Experimental local inference worker. Runtime and public weights download only. */
const CDN='https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const DET='Xenova/owlvit-base-patch32', SAM='Xenova/slimsam-77-uniform';
const labels={bread:['a bread roll','a slice of bread','a croissant','a scone','a muffin','a piece of bread','an animal shaped bread'],sweets:['a cookie','a cake','a pastry','a donut','a piece of confectionery'],objects:['an individual product','a toy','a piece of tableware','a small object']};
const status=(message)=>self.postMessage({type:'progress',message});
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const area=b=>Math.max(0,b.xmax-b.xmin)*Math.max(0,b.ymax-b.ymin);
function intersection(a,b){return Math.max(0,Math.min(a.xmax,b.xmax)-Math.max(a.xmin,b.xmin))*Math.max(0,Math.min(a.ymax,b.ymax)-Math.max(a.ymin,b.ymin))}
function iou(a,b){let i=intersection(a,b);return i/Math.max(1,area(a)+area(b)-i)}
function boxes(d,w,h){let out=[];for(let x of d.sort((a,b)=>b.score-a.score)){if(!x.box||!Number.isFinite(x.score)||x.score<.075)continue;let b={xmin:clamp(Math.round(x.box.xmin),0,w),ymin:clamp(Math.round(x.box.ymin),0,h),xmax:clamp(Math.round(x.box.xmax),0,w),ymax:clamp(Math.round(x.box.ymax),0,h)};if(!Object.values(b).every(Number.isFinite)||area(b)<w*h*.003||b.xmax-b.xmin<12||b.ymax-b.ymin<12)continue;if(out.some(z=>iou(z.box,b)>.48))continue;out.push({box:b,score:x.score});if(out.length>=30)break}return out}
function chooseMask(maskTensor,scores,b,w,h){let n=w*h, data=maskTensor.data, dims=maskTensor.dims;if(dims.at(-2)!==h||dims.at(-1)!==w||data.length%n)throw Error('AIマスクのサイズが一致しません');let best=null;for(let k=0;k<data.length/n;k++){let v=data.subarray(k*n,(k+1)*n),count=0,inside=0,x0=w,y0=h,x1=0,y1=0;for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(v[y*w+x]){count++;x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x+1);y1=Math.max(y1,y+1);if(x>=b.xmin&&x<b.xmax&&y>=b.ymin&&y<b.ymax)inside++}if(!count)continue;let tight={xmin:x0,ymin:y0,xmax:x1,ymax:y1},cover=inside/Math.max(1,area(b)),purity=inside/count,overlap=iou(tight,b),q=Number(scores[k]);if(!Number.isFinite(q)||q<.40||cover<.19||purity<.58||overlap<.22||count>area(b)*1.65)continue;let rank=q*.4+overlap*.4+purity*.2;if(!best||rank>best.rank)best={mask:new Uint8Array(v),box:tight,rank,quality:q,count}}return best}
function maskOverlap(a,b){let inter=0;for(let i=0;i<a.mask.length;i++)if(a.mask[i]&&b.mask[i])inter++;return inter/Math.max(1,Math.min(a.count,b.count))}
function dispose(x){try{x?.dispose?.()}catch{}}
function tensorCleanup(inputs){for(let v of Object.values(inputs||{}))dispose(v)}
async function run({images,category,limit}){
 const t0=performance.now();status('AI実行環境を読み込み中…');
 const {env,pipeline,SamModel,AutoProcessor,RawImage}=await import(CDN);
 env.allowLocalModels=false;env.useBrowserCache=true;env.backends.onnx.wasm.numThreads=1;env.backends.onnx.wasm.proxy=false;
 const progress=(p)=>{if(p.status==='progress')status(`AIモデル取得中 ${Math.round(p.progress||0)}% · ${String(p.file||'').split('/').pop()}`);else if(p.status==='initiate')status('AIモデルを準備中…')};
 let detector,model,processor,records=[];
 try{
  detector=await pipeline('zero-shot-object-detection',DET,{device:'wasm',dtype:'q8',progress_callback:progress});
  for(let i=0;i<images.length;i++){let {width:w,height:h,rgb}=images[i];let raw=new RawImage(new Uint8ClampedArray(rgb),w,h,3);status(`写真 ${i+1}/${images.length} · パンなどの位置を認識中…`);let d=await detector(raw,labels[category]||labels.bread,{threshold:.075,top_k:60});let candidates=boxes(d,w,h);records.push({raw,w,h,candidates});}
  await detector.dispose();detector=null;
  if(!records.some(r=>r.candidates.length)){self.postMessage({type:'done',reports:records.map(()=>({detected:0,accepted:0})),elapsed:Math.round((performance.now()-t0)/1000)});return;}
  status('輪郭認識AIを準備中…');model=await SamModel.from_pretrained(SAM,{device:'wasm',dtype:'q8',progress_callback:progress});processor=await AutoProcessor.from_pretrained(SAM);
  let total=0,reports=[];
  for(let i=0;i<records.length;i++){
   const {raw,w,h,candidates}=records[i];let accepted=[];let base=null,embedding=null;
   try{
    if(candidates.length&&total<limit){base=await processor(raw,{input_points:[[[w/2,h/2]]]});embedding=await model.get_image_embeddings(base);}
    for(let j=0;j<candidates.length&&total+accepted.length<limit;j++){
     let b=candidates[j].box;status(`写真 ${i+1}/${records.length} · 輪郭 ${j+1}/${candidates.length}`);let inputs=null,outputs=null,masks=null;
     try{
      inputs=await processor(raw,{input_points:[[[Math.round((b.xmin+b.xmax)/2),Math.round((b.ymin+b.ymax)/2)]]]});
      outputs=await model({...inputs,...embedding});masks=await processor.post_process_masks(outputs.pred_masks,inputs.original_sizes,inputs.reshaped_input_sizes);
      let best=chooseMask(masks[0],outputs.iou_scores.data,b,w,h);if(best&&!accepted.some(a=>maskOverlap(a,best)>.62))accepted.push(best);
     }finally{tensorCleanup(inputs);dispose(outputs?.pred_masks);dispose(outputs?.iou_scores);for(let m of masks||[])dispose(m)}
    }
   }finally{tensorCleanup(base);tensorCleanup(embedding)}
   accepted.sort((a,b)=>{let row=Math.max(1,h*.12);return Math.round((a.box.ymin+a.box.ymax)/2/row)-Math.round((b.box.ymin+b.box.ymax)/2/row)||a.box.xmin-b.box.xmin});
   reports.push({detected:candidates.length,accepted:accepted.length});total+=accepted.length;
   const results=accepted.map(a=>({mask:a.mask.buffer,quality:a.quality}));self.postMessage({type:'result',index:i,results},results.map(a=>a.mask));
  }
  self.postMessage({type:'done',reports,elapsed:Math.round((performance.now()-t0)/1000)});
 }finally{try{await detector?.dispose()}catch{}try{await model?.dispose()}catch{}}
}
self.onmessage=e=>{if(e.data?.type==='run')run(e.data).catch(err=>self.postMessage({type:'error',message:String(err?.message||err)}))};
