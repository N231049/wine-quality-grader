const FIELDS=[
 {key:"fixed_acidity",label:"Fixed acidity",unit:"g/dm³"},
 {key:"volatile_acidity",label:"Volatile acidity",unit:"g/dm³"},
 {key:"citric_acid",label:"Citric acid",unit:"g/dm³"},
 {key:"residual_sugar",label:"Residual sugar",unit:"g/dm³"},
 {key:"chlorides",label:"Chlorides",unit:"g/dm³"},
 {key:"free_sulfur_dioxide",label:"Free sulfur dioxide",unit:"mg/dm³"},
 {key:"total_sulfur_dioxide",label:"Total sulfur dioxide",unit:"mg/dm³"},
 {key:"density",label:"Density",unit:"g/cm³"},
 {key:"pH",label:"pH",unit:""},
 {key:"sulphates",label:"Sulphates",unit:"g/dm³"},
 {key:"alcohol",label:"Alcohol",unit:"% vol."}
];
const fields=document.getElementById("fields");
fields.innerHTML=FIELDS.map(f=>"<div class=\"field\"><label for=\"v-"+f.key+"\">"+f.label+(f.unit?" ("+f.unit+")":"")+"</label><input id=\"v-"+f.key+"\" type=\"number\" step=\"any\" required></div>").join("");
const form=document.getElementById("wineForm");
const statusBox=document.getElementById("status");
form.addEventListener("submit",async event=>{
 event.preventDefault();
 if(!form.reportValidity())return;
 const button=document.getElementById("submitButton");
 const payload={color:document.getElementById("wineColor").value,model:document.getElementById("modelName").value,features:{}};
 FIELDS.forEach(f=>payload.features[f.key]=Number(document.getElementById("v-"+f.key).value));
 button.disabled=true;
 button.textContent="Estimating…";
 statusBox.classList.remove("error");
 statusBox.textContent="Loading the dataset and training the models if this is the first run…";
 try{
  const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||"Prediction failed.");
  document.getElementById("resultValue").innerHTML=data.predicted_quality.toFixed(2)+" <span>/ 10</span>";
  document.getElementById("resultBand").textContent=data.grade+" estimated quality";
  document.getElementById("resultText").textContent=(payload.model==="random_forest"?"Random Forest":"Decision Tree")+" prediction for "+payload.color.toLowerCase()+" wine.";
  document.getElementById("modelAccuracy").textContent="Held-out test MAE: "+data.mae.toFixed(2)+" quality points.";
  statusBox.textContent="Prediction complete.";
 }catch(error){
  statusBox.classList.add("error");
  statusBox.textContent=error.message+" Check the CSV files in backend/data and the PowerShell output.";
  document.getElementById("resultText").textContent="No result yet. Correct the issue above and try again.";
 }finally{
  button.disabled=false;
  button.textContent="Estimate quality";
 }
});
