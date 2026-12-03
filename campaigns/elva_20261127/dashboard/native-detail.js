// Local evidence viewer only. No requests, training controls, or image uploads.
function nativeDetail(){
 const n=D.native_detail??{}, runs=n.runs??[];
 const pre=n.preflight?.status==='passed';
 const observation=n.observation??{};
 const note=observation.note?`<div class="notice"><strong>Read-only monitoring update · ${esc(observation.checked_utc)}</strong><p>${esc(observation.note)}</p>${String(observation.wandb_url??'').startsWith('https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/')?`<a href="${esc(observation.wandb_url)}" target="_blank" rel="noreferrer">Verified live W&B run ↗</a>`:''}</div>`:'';
 const progress=runs.map(r=>`<tr><td>${esc(r.arm)}</td><td>${esc(r.status)}</td><td>${r.history?.length??0}/12</td><td>${r.url?`<a href="${esc(r.url)}" target="_blank" rel="noreferrer">Own W&B run ↗</a>`:'Not yet logged'}</td></tr>`).join('');
 $('#content').innerHTML=`<h2>Native detail · matched resolution ablation</h2>
 ${note}<div class="notice"><strong>${esc(n.status??'not launched')}</strong><p>Downloaded artifact snapshot — production preflight: ${pre?'passed':'pending in the last synchronized snapshot'}. Cloud artifact audit: ${n.cloud_audit_passed?'passed':'not complete'}. Supervisor acceptance: ${n.accepted?'passed':'pending'}. A submitted app is not evidence of a completed epoch.</p></div>
 <div class="panel"><h3>One difference: detail inside the same 256-pixel footprint</h3><p><strong>Reduced detail:</strong> area downsample 256 → 128, then bilinear upsample 128 → 256 before common augmentation. <strong>Native detail:</strong> retain the original native crop. Upsampling does not restore removed detail.</p><p>Both arms: identical original W0 / fresh AdamW; 12 × 291 updates, batch 16, learning rate / weight decay 1e-4; frozen BN buffers, trainable affine parameters. Identical centers, targets and keyed augmentation. 204 training / 36 validation / 60 unopened test patients.</p><p>Full-image sliding windows use image dimensions, not reference-mask locations. Native pixel footprints vary in physical size. UMD voxel-index image/mask pairing has an unverified mask-affine caveat. These native-grid scores are NOT a matched comparison with historical resized-grid Dice. Initial scores can differ between views despite identical weights.</p>${n.launch?.app_url?`<a href="${esc(n.launch.app_url)}" target="_blank" rel="noreferrer">Existing Modal job ↗</a>`:''}</div>
 <div class="panel scroll"><table><thead><tr><th>Arm</th><th>Evidence status</th><th>Completed epochs</th><th>Live curves</th></tr></thead><tbody>${progress}</tbody></table></div>
 ${auditedComparison(['reduced_detail','native_detail'],n.accepted?[{paired:n.paired??[]}]:[])}
 <div class="controls"><label>Arm<select id="native-arm">${runs.map((r,i)=>`<option value="${i}">${esc(r.arm)}</option>`).join('')}</select></label><label>Checkpoint<select id="native-phase"><option value="final">Final epoch 12 (primary)</option><option value="best">Validation-best (initial W0 eligible)</option></select></label></div>
 <div id="native-run"></div>`;
 if(!runs.length)return;
 const update=()=>showNativeRun(runs[+$('#native-arm').value],$('#native-phase').value);
 $('#native-arm').onchange=update;$('#native-phase').onchange=update;update();
}

function showNativeRun(run,phase){
 const report=run.metrics?.[phase],latest=(run.history??[]).at(-1);
 const summary=report?.summary??latest??{};
 const metric=key=>summary[`${report?phase:'val'}/${key}`];
 const cards=[['Patient Dice','patient_dice'],['Component recall','lesion_recall'],
  ['Small native-voxel proxy recall','small_voxel_proxy_recall'],['FP / patient','false_positives_per_patient'],
  ['Predicted foreground fraction','mean_foreground_fraction_pred'],['Reference foreground fraction','mean_foreground_fraction_gt']];
 const manifest=run.qualitative?.[phase]??{},views=run.input_views??{};
 const errors=run.error_review?.[phase];
 const errorPanel=errors?`<details class="panel" open><summary>Low-Dice inspection · all ${errors.rows.length} patients, lowest first</summary><p>These are observed error patterns, not clinical causes. Precision/recall below refer to voxels; component counts are separate. Clicking a patient shows its largest reference-mask slice for posthoc review only—this never selects inference windows or training data.</p><div class="scroll"><table><thead><tr><th>Inspect patient</th><th>Patient Dice</th><th>Voxel recall / precision</th><th>Detected components</th><th>FP components</th><th>Observed errors</th></tr></thead><tbody>${errors.rows.map(r=>`<tr><td><button data-native-review="${esc(r.patient)}" data-native-slice="${r.largest_reference_slice}">${esc(r.patient)}</button></td><td>${number(r.dice)}</td><td>${number(r.voxel_recall)} / ${number(r.voxel_precision)}</td><td>${r.components_detected}/${r.components_total}</td><td>${r.fp_components}</td><td>${esc(r.flags.join('; '))}<br>FP voxels: ${r.fp}; annotated background: ${r.fp_background}; wall: ${r.fp_wall}. Missed positive slices: ${r.positive_slices_no_overlap}/${r.positive_slices}.</td></tr>`).join('')}</tbody></table></div></details>`:'';
 $('#native-run').innerHTML=`<div class="panel"><h3>${esc(run.arm)} · ${esc(phase)}</h3><p>${esc(run.status)}.</p>
 <p>${report?(D.native_detail?.accepted?'Finished checkpoint metrics; full cloud audit and separate actual-checkpoint review accepted.':'Finished checkpoint metrics; comparison still requires accepted full audit.'):latest?`Latest completed epoch ${latest.epoch}; these are provisional, NOT finished ${phase}-checkpoint metrics.`:'No completed training epoch in this snapshot; no final Dice is claimed.'}</p>
 <div class="grid">${cards.map(([label,key])=>`<div>${label}<div class="big">${number(metric(key))}</div></div>`).join('')}</div>
 <p>Initial native-view Dice: ${number(run.initial_dice)}. Native-grid validation Dice by epoch:</p>${curve(run.history??[],run.initial_dice??null)}</div>
 <div class="notice">Small is a TRAIN-derived native-voxel proxy (cutoff ${number(run.small_voxel_cutoff)}), not a clinical diameter. Detection requires ≥10% reference-component overlap. One fold/seed and reused validation cannot establish clinical benefit or generalization. Inspect recall together with false positives and foreground burden.</div>
 ${errorPanel}<h3>Source MRI → reference → stitched prediction → errors</h3><p>The first panel is the <strong>native source MRI</strong>, NOT the degraded tile actually consumed by the reduced-detail model. Exact input examples are below.</p>
 <p>${manifest.local_rows??0} / ${manifest.cloud_manifest_rows??0} manifest-listed ${phase} images available locally. ${manifest.cloud_manifest_rows?'Missing local images may remain in private W&B / cloud output; this is not a missing-cloud-output claim.':'Complete per-slice exports are produced after training, not fabricated during startup.'} Local disk is protected; only verified retained files are shown.</p><div id="viewer"></div>
 <h3>Native source tile vs actual model input tile</h3><p>Middle slice / middle inference window per patient, chosen without annotations; no training augmentation. Left = native source tile. Right = ${run.arm==='reduced_detail'?'intentionally reduced-detail input (256→128→256)':'native-detail input'}. ${views.local_rows??0} / ${views.cloud_manifest_rows??0} probes retained locally.</p><div id="native-probes"></div>`;
 sliceViewer(manifest.rows??[],run.prefix,false,{key:'native',labels:['Native source MRI · not degraded tile','GT · cyan','Stitched prediction · yellow','TP green / FN cyan / FP pink']});
 document.querySelectorAll('[data-native-review]').forEach(button=>button.onclick=()=>{
  const patient=$('#patient'),slider=$('#slice');if(!patient||!slider)return;
  if(![...patient.options].some(o=>o.value===button.dataset.nativeReview))return;
  patient.value=button.dataset.nativeReview;patient.onchange();
  const rows=(manifest.rows??[]).filter(r=>r.patient===patient.value);
  const index=rows.findIndex(r=>r.slice===+button.dataset.nativeSlice);
  if(index>=0){slider.value=index;slider.oninput();}
  $('#viewer').scrollIntoView({block:'start'});
 });
 const probes=views.rows??[];
 if(!probes.length){$('#native-probes').innerHTML='<div class="empty">Actual-input probes pending export or selective local retrieval. No placeholder MRI is shown.</div>';return;}
 $('#native-probes').innerHTML=`<label>Input-probe patient<select id="native-probe-patient">${probes.map((r,i)=>`<option value="${i}">${esc(r.patient)} · slice ${r.slice}</option>`).join('')}</select></label><img id="native-probe-image" class="scan" style="max-width:900px" alt="Native source tile on left, actual model input tile on right">`;
 const draw=()=>{$('#native-probe-image').src=run.prefix+probes[+$('#native-probe-patient').value].image};
 $('#native-probe-patient').onchange=draw;draw();
}
