import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = id => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const stage = $("videoWrap");
let stream = null, landmarker = null, running = false, cameraMode = "environment";
let raf = 0, lastVideoTime = -1, reps = 0, repPhase = "seek-top";
let videoObjectUrl = null, mediaSourceMode = "camera";
let reportSamples={elbow:[],shoulder:[],tracked:0,frames:0};
let angleSamples = [], filteredElbow = null, lastGoodAngleAt = 0;
let topFrames = 0, bottomFrames = 0, lastRepAt = 0;

const connections = [
 [11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],
 [23,25],[25,27],[24,26],[26,28],[27,31],[28,32],[15,17],[15,19],[15,21],[16,18],[16,20],[16,22]
];
function setText(id, value){$(id).textContent=value;}
function setCheck(id, value, good=false){const el=$(id);el.textContent=value;el.classList.toggle("good",good);}
function angle(a,b,c){
  const v1={x:a.x-b.x,y:a.y-b.y,z:a.z??0},v2={x:c.x-b.x,y:c.y-b.y,z:c.z??0};
  const dot=v1.x*v2.x+v1.y*v2.y+v1.z*v2.z;
  const m=Math.hypot(v1.x,v1.y,v1.z)*Math.hypot(v2.x,v2.y,v2.z);
  return m?Math.acos(Math.max(-1,Math.min(1,dot/m)))*180/Math.PI:null;
}
function visible(p, ids, threshold=.6){return ids.every(i=>p[i] && (p[i].visibility??1)>threshold);}
function median(values){const a=[...values].sort((x,y)=>x-y);return a[Math.floor(a.length/2)];}
function resetAngleFilter(){angleSamples=[];filteredElbow=null;lastGoodAngleAt=0;}
function smoothAngle(raw){
  if(!Number.isFinite(raw))return null;
  // A short median window removes single-frame landmark jumps.
  angleSamples.push(raw);if(angleSamples.length>5)angleSamples.shift();
  const med=median(angleSamples);
  // Reject isolated implausible jumps instead of letting them shake the display.
  if(filteredElbow!==null && Math.abs(med-filteredElbow)>38 && angleSamples.length>=3){
    angleSamples.shift();
    return filteredElbow;
  }
  filteredElbow=filteredElbow===null?med:filteredElbow*.78+med*.22;
  lastGoodAngleAt=Date.now();
  return filteredElbow;
}
function drawPose(p){
  const w=canvas.width,h=canvas.height;ctx.clearRect(0,0,w,h);
  ctx.lineWidth=Math.max(3,w/300);ctx.lineCap="round";ctx.strokeStyle="#65e6b4";
  for(const [a,b] of connections){if((p[a].visibility??1)>.4&&(p[b].visibility??1)>.4){ctx.beginPath();ctx.moveTo((1-p[a].x)*w,p[a].y*h);ctx.lineTo((1-p[b].x)*w,p[b].y*h);ctx.stroke();}}
  for(const i of [11,12,13,14,15,16,23,24,25,26,27,28])if((p[i].visibility??1)>.4){
    ctx.beginPath();ctx.fillStyle=[11,12,23,24].includes(i)?"#ffd166":"#f7fbff";ctx.arc((1-p[i].x)*w,p[i].y*h,Math.max(3,w/180),0,Math.PI*2);ctx.fill();
  }
}
function coach(title, detail, tip){$("coachStatus").querySelector("b").textContent=title;$("coachStatus").querySelector("small").textContent=detail;setText("coachTip",tip);}
function updateRepCounter(value){
  // Count only a complete top -> bottom -> top cycle, with confirmation frames.
  if(value>148){topFrames++;bottomFrames=0;}else if(value<118){bottomFrames++;topFrames=0;}else{topFrames=0;bottomFrames=0;}
  if(repPhase==="seek-top" && topFrames>=3)repPhase="at-top";
  else if(repPhase==="at-top" && bottomFrames>=3)repPhase="at-bottom";
  else if(repPhase==="at-bottom" && topFrames>=3 && Date.now()-lastRepAt>650){
    reps++;lastRepAt=Date.now();setText("repCount",reps);setText("sideReps",reps);repPhase="at-top";
  }
}
function analyze(result){
  if(mediaSourceMode==="file")reportSamples.frames++;
  if(!result.landmarks?.length){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    setCheck("bodyCheck","Не найден");setCheck("shoulderCheck","Нет данных");setCheck("elbowCheck","Нет данных");setCheck("motionCheck","Ожидание");
    setText("frameQuality","Низкое");coach("Тело не обнаружено","Ожидание устойчивого распознавания","Попробуй изменить положение камеры и не закрывай руку корпусом или стойкой.");
    if(Date.now()-lastGoodAngleAt>1200){setText("elbowAngle","—");}
    return;
  }
  const p=result.landmarks[0];drawPose(p);
  setCheck("bodyCheck","Обнаружено",true);
  const shoulders=visible(p,[11,12],.55);
  setCheck("shoulderCheck",shoulders?"Да":"Частично",shoulders);
  let shoulderAngle=null;
  if(shoulders)shoulderAngle=Math.round(Math.atan2(p[12].y-p[11].y,p[12].x-p[11].x)*180/Math.PI);
  if(shoulderAngle!==null){setText("shoulderAngle",Math.abs(shoulderAngle));setText("sideShoulder",Math.abs(shoulderAngle));setText("shoulderHint","Линия плеч относительно кадра");if(mediaSourceMode==="file")reportSamples.shoulder.push(Math.abs(shoulderAngle));}
  else{setText("shoulderAngle","—");setText("sideShoulder","—");setText("shoulderHint","Плечи плохо видны");}

  const candidates=[];
  for(const [s,e,w] of [[11,13,15],[12,14,16]]){
    if(visible(p,[s,e,w],.6)){
      const imageAngle=angle(p[s],p[e],p[w]);
      const world=result.worldLandmarks?.[0];
      const worldOk=world && [s,e,w].every(i=>world[i]);
      const measured=worldOk?angle(world[s],world[e],world[w]):imageAngle;
      const confidence=Math.min(p[s].visibility??1,p[e].visibility??1,p[w].visibility??1);
      if(measured!==null)candidates.push({value:measured,confidence,side:s===11?"левая":"правая",is3d:!!worldOk});
    }
  }
  candidates.sort((a,b)=>b.confidence-a.confidence);
  const chosen=candidates[0];
  if(chosen){
    const stable=smoothAngle(chosen.value);
    if(mediaSourceMode==="file"){reportSamples.elbow.push(stable);reportSamples.tracked++;}
    setText("elbowAngle",Math.round(stable));
    setCheck("elbowCheck",chosen.is3d?"3D · "+chosen.side:"2D · "+chosen.side,true);
    updateRepCounter(stable);
    setCheck("motionCheck","Отслеживается",true);
    setText("frameQuality",chosen.confidence>.8?"Хорошее":"Среднее");
    coach("Положение отслеживается","Угол сглаживается по нескольким кадрам","Счётчик срабатывает после полного цикла: верхнее положение → нижнее → верхнее. Для точности держи локоть и запястье открытыми для камеры.");
  }else{
    setCheck("elbowCheck","Суставы не видны");setCheck("motionCheck","Нет надёжных данных");setText("frameQuality","Низкое");
    if(Date.now()-lastGoodAngleAt>1200)setText("elbowAngle","—");
    coach("Недостаточно данных","Не удаётся надёжно определить локоть","Проверь, чтобы плечо, локоть и запястье были видны одновременно. Не закрывай руку грифом или стойкой.");
  }
}
async function loadModel(){
  if(landmarker)return landmarker;
  setText("cameraState","ЗАГРУЗКА AI");
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",delegate:"GPU"},runningMode:"VIDEO",numPoses:1,minPoseDetectionConfidence:.6,minPosePresenceConfidence:.6,minTrackingConfidence:.6});
  return landmarker;
}
function resetAnalysisCounters(){
  reps=0;repPhase="seek-top";topFrames=0;bottomFrames=0;lastRepAt=0;lastVideoTime=-1;
  reportSamples={elbow:[],shoulder:[],tracked:0,frames:0};
  resetAngleFilter();setText("repCount","0");setText("sideReps","0");
  setText("elbowAngle","—");setText("shoulderAngle","—");setText("shoulderHint","Ожидание данных");
  if($("finalReport"))$("finalReport").hidden=true;
}
function setTrackingActive(active){
  setText("trackingText",active?"ТРЕКИНГ АКТИВЕН":"ТРЕКИНГ ВЫКЛЮЧЕН");
  document.querySelector(".tracking-pill").classList.toggle("active",active);
}
async function startCamera(){
  try{
    if(stream)stopCamera();
    if(videoObjectUrl){URL.revokeObjectURL(videoObjectUrl);videoObjectUrl=null;}
    video.removeAttribute("src");video.load();mediaSourceMode="camera";
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:cameraMode},width:{ideal:1280},height:{ideal:720}}});
    video.srcObject=stream;await video.play();$("placeholder").classList.add("hidden");
    $("switchBtn").disabled=false;$("fullscreenBtn").disabled=false;setText("toggleBtn","Выключить камеру");
    $("headerStatus").classList.add("on");setText("headerStatus","КАМЕРА АКТИВНА");setText("cameraState","АНАЛИЗ АКТИВЕН");
    setText("trackingText","ТРЕКИНГ АКТИВЕН");document.querySelector(".tracking-pill").classList.add("active");
    await loadModel();running=true;predict();
  }catch(e){
    console.error(e);setText("cameraState","ОШИБКА КАМЕРЫ");coach("Не удалось запустить камеру",e.name==="NotAllowedError"?"Разреши доступ к камере в браузере":"Проверь подключение камеры и HTTPS","Разреши сайту доступ к камере. Если сайт открыт не по HTTPS, камера может быть заблокирована.");
    $("placeholder").classList.remove("hidden");
  }
}
function stopCamera(){
  running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.pause();video.srcObject=null;mediaSourceMode="camera";
  ctx.clearRect(0,0,canvas.width,canvas.height);$("placeholder").classList.remove("hidden");resetAngleFilter();
  setText("toggleBtn","Включить камеру");setText("cameraState","ОЖИДАНИЕ");setText("headerStatus","КАМЕРА НЕ ЗАПУЩЕНА");$("headerStatus").classList.remove("on");
  setText("trackingText","ТРЕКИНГ ВЫКЛЮЧЕН");document.querySelector(".tracking-pill").classList.remove("active");$("switchBtn").disabled=true;$("fullscreenBtn").disabled=true;
  coach("Ожидание камеры","Включи камеру для начала анализа","Поставь камеру сбоку от скамьи. Желательно, чтобы были видны плечо, локоть, запястье и таз.");
}
function predict(){
  if(!running)return;
  if(video.readyState>=2&&video.currentTime!==lastVideoTime){
    lastVideoTime=video.currentTime;
    if(canvas.width!==video.videoWidth||canvas.height!==video.videoHeight){canvas.width=video.videoWidth;canvas.height=video.videoHeight;}
    analyze(landmarker.detectForVideo(video,performance.now()));
  }
  raf=requestAnimationFrame(predict);
}
function startVideoAnalysis(){
  if(!video.src || mediaSourceMode!=="file")return;
  if(stream)stopCamera();
  loadModel().then(async()=>{
    resetAnalysisCounters();
    running=true;
    $("placeholder").classList.add("hidden");
    $("fullscreenBtn").disabled=false;
    $("switchBtn").disabled=true;
    $("analyzeVideoBtn").disabled=true;
    $("pauseVideoBtn").disabled=false;
    setTrackingActive(true);
    setText("cameraState","АНАЛИЗ ВИДЕО");
    setText("headerStatus","АНАЛИЗ ВИДЕО");$("headerStatus").classList.add("on");
    setText("uploadStatus","Идёт покадровый анализ. Не закрывай вкладку до окончания воспроизведения.");
    await video.play();
    predict();
  }).catch(e=>{
    console.error(e);setText("uploadStatus","Не удалось загрузить модель анализа. Проверь подключение к интернету и попробуй снова.");
    coach("Ошибка анализа","Не удалось запустить модель","Для первого запуска требуется интернет-соединение.");
  });
}
$("videoFile").addEventListener("change",e=>{
  const file=e.target.files?.[0];if(!file)return;
  if(!file.type.startsWith("video/")){setText("uploadStatus","Выбери видеофайл.");return;}
  if(stream)stopCamera();
  running=false;cancelAnimationFrame(raf);
  if(videoObjectUrl)URL.revokeObjectURL(videoObjectUrl);
  videoObjectUrl=URL.createObjectURL(file);
  mediaSourceMode="file";video.srcObject=null;video.src=videoObjectUrl;video.muted=true;video.playsInline=true;
  video.load();resetAnalysisCounters();
  setText("uploadFileName",file.name);
  setText("uploadStatus","Видео загружено. Нажми «Анализировать видео», чтобы начать.");
  $("analyzeVideoBtn").disabled=false;$("pauseVideoBtn").disabled=true;
  $("toggleBtn").textContent="Включить камеру";
  $("switchBtn").disabled=true;$("fullscreenBtn").disabled=false;
  $("placeholder").classList.add("hidden");
  video.onloadedmetadata=()=>{
    if(canvas.width!==video.videoWidth||canvas.height!==video.videoHeight){canvas.width=video.videoWidth;canvas.height=video.videoHeight;}
    setText("cameraState","ВИДЕО ГОТОВО");
    coach("Видео загружено","Готово к покадровому анализу","Нажми «Анализировать видео». Анализ будет идти одновременно с воспроизведением.");
  };
});
$("analyzeVideoBtn").addEventListener("click",startVideoAnalysis);
$("pauseVideoBtn").addEventListener("click",()=>{
  if(video.paused){video.play().then(()=>{running=true;predict();setText("pauseVideoBtn","Ⅱ Пауза");});}
  else{video.pause();running=false;cancelAnimationFrame(raf);setText("pauseVideoBtn","▶ Продолжить");}
});
function average(a){return a.length?a.reduce((s,v)=>s+v,0)/a.length:null;}
function formatMetric(v){return v===null||!Number.isFinite(v)?"—":Math.round(v)+"°";}
function buildFinalReport(){
  const s=reportSamples, avgElbow=average(s.elbow), minElbow=s.elbow.length?Math.min(...s.elbow):null;
  const avgShoulder=average(s.shoulder), coverage=s.frames?Math.round(s.tracked/s.frames*100):0;
  const duration=Number.isFinite(video.duration)?video.duration:0;
  const mm=Math.floor(duration/60),ss=Math.floor(duration%60);
  $("reportReps").textContent=String(reps);
  $("reportElbowAvg").textContent=formatMetric(avgElbow);
  $("reportElbowMin").textContent=formatMetric(minElbow);
  $("reportShoulderAvg").textContent=formatMetric(avgShoulder);
  $("reportTracking").textContent=coverage+"%";
  $("reportDuration").textContent=mm+":"+String(ss).padStart(2,"0");
  $("reportSummary").textContent=s.elbow.length
    ?`Обработано ${s.frames} кадров. Надёжный угол локтя получен в ${coverage}% кадров.`
    :"Не удалось получить достаточно надёжных данных о локте. Попробуй видео, где рука полностью видна сбоку.";
  const notes=[];
  if(coverage<50)notes.push("Низкая стабильность распознавания: проверь ракурс, освещение и отсутствие перекрытий.");
  else if(coverage<80)notes.push("Средняя стабильность распознавания: часть кадров могла быть пропущена.");
  else notes.push("Распознавание тела было достаточно стабильным на большей части видео.");
  if(reps===0)notes.push("Повторения не распознаны. Возможно, движение было неполным или локоть не был виден.");
  else notes.push("Счётчик зарегистрировал только полные циклы разгибания и сгибания по порогам алгоритма.");
  if(avgShoulder!==null)notes.push("Средний наклон линии плеч относительно горизонтали кадра: "+Math.round(avgShoulder)+"°; это зависит от положения камеры.");
  $("reportFeedback").innerHTML="<b>Комментарий анализа</b><ul>"+notes.map(n=>"<li>"+n+"</li>").join("")+"</ul>";
  $("finalReport").hidden=false;
  window.lastBenchReport=[
    "BenchPress AI — итоговый отчёт",
    "Повторения: "+reps,
    "Средний угол локтя: "+formatMetric(avgElbow),
    "Минимальный угол локтя: "+formatMetric(minElbow),
    "Средний наклон плеч: "+formatMetric(avgShoulder),
    "Качество отслеживания: "+coverage+"%",
    "Длительность видео: "+mm+":"+String(ss).padStart(2,"0"),
    "",
    ...notes,
    "",
    "Ориентировочная оценка по видео; не медицинское заключение."
  ].join("\n");
}
$("downloadReportBtn").addEventListener("click",()=>{
  const blob=new Blob([window.lastBenchReport||"Отчёт пока не сформирован."],{type:"text/plain;charset=utf-8"});
  const url=URL.createObjectURL(blob);const a=document.createElement("a");
  a.href=url;a.download="BenchPress_AI_отчёт.txt";a.click();URL.revokeObjectURL(url);
});
video.addEventListener("ended",()=>{
  if(mediaSourceMode==="file"){
    running=false;cancelAnimationFrame(raf);setTrackingActive(false);
    setText("pauseVideoBtn","▶ Повторить");$("analyzeVideoBtn").disabled=false;
    setText("uploadStatus","Анализ завершён. Итоговый отчёт сформирован ниже.");
    buildFinalReport();
    setText("cameraState","АНАЛИЗ ЗАВЕРШЁН");
    coach("Анализ завершён","Видео обработано","Проверь показатели и повторения. Результат зависит от видимости тела и ракурса съёмки.");
  }
});
$("toggleBtn").addEventListener("click",()=>stream?stopCamera():startCamera());
$("startBtn").addEventListener("click",startCamera);
$("switchBtn").addEventListener("click",async()=>{cameraMode=cameraMode==="user"?"environment":"user";await startCamera();});
function isAppleMobileSafari(){
  const ua=navigator.userAgent;
  return /iPhone|iPad|iPod/i.test(ua) || (navigator.platform==="MacIntel" && navigator.maxTouchPoints>1);
}
function enterFallbackFullscreen(){
  stage.classList.add("is-fallback-fullscreen");
  document.body.classList.add("fullscreen-lock");
  setText("fullscreenBtn","⤢ Выйти из полного экрана");
}
function exitFallbackFullscreen(){
  stage.classList.remove("is-fallback-fullscreen");
  document.body.classList.remove("fullscreen-lock");
  setText("fullscreenBtn","⛶ На весь экран");
}
async function toggleFullscreen(){
  // iOS Safari does not reliably implement Element.requestFullscreen().
  // Use a fixed-position viewport mode so the canvas overlay and HUD remain visible.
  if(stage.classList.contains("is-fallback-fullscreen")){
    exitFallbackFullscreen();return;
  }
  if(document.fullscreenElement){
    try{await document.exitFullscreen();}catch(e){}
    return;
  }
  if(isAppleMobileSafari() || !stage.requestFullscreen){
    enterFallbackFullscreen();return;
  }
  try{await stage.requestFullscreen();}
  catch(e){enterFallbackFullscreen();}
}
$("fullscreenBtn").addEventListener("click",toggleFullscreen);
$("fullscreenExitBtn").addEventListener("click",exitFallbackFullscreen);
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&stage.classList.contains("is-fallback-fullscreen"))exitFallbackFullscreen();});

$("resetBtn").addEventListener("click",resetAnalysisCounters);
$("helpBtn").addEventListener("click",()=>$("helpDialog").showModal());
$("closeHelp").addEventListener("click",()=>$("helpDialog").close());
document.addEventListener("fullscreenchange",()=>setText("fullscreenBtn",document.fullscreenElement?"⤢ Выйти из полного экрана":"⛶ На весь экран"));
window.addEventListener("resize",()=>{if(video.videoWidth){canvas.width=video.videoWidth;canvas.height=video.videoHeight;}});
if("serviceWorker" in navigator)window.addEventListener("load",()=>navigator.serviceWorker.register("./sw.js").catch(()=>{}));
