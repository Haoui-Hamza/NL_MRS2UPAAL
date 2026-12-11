import os 
import re 
import json 
import argparse 
import tempfile 
import subprocess 
from collections import defaultdict 
from datetime import datetime ,timezone 

VERIFYTA =os .environ .get ("VERIFYTA","/home/user/Desktop/uppaal-5.0.0-linux64/bin/verifyta")
TIMEOUT_S =30 





def check_property (model_path :str ,prop :str ):
    with tempfile .TemporaryDirectory ()as tmp :
        qfile =os .path .join (tmp ,"q.q")
        with open (qfile ,"w")as f :
            f .write (prop +"\n")
        proc =subprocess .Popen (
        [VERIFYTA ,"-q","-s",model_path ,qfile ],
        stdout =subprocess .PIPE ,stderr =subprocess .PIPE ,text =True ,
        )
        started =False 
        try :
            for line in proc .stdout :
                if line .startswith ("Verifying formula"):
                    started =True 
                    break 
        finally :
            if proc .poll ()is None :
                proc .kill ()
            try :
                _ ,err =proc .communicate (timeout =TIMEOUT_S )
            except subprocess .TimeoutExpired :
                proc .kill ()
                _ ,err =proc .communicate ()

    errors =[m .strip ()for m in re .findall (r"\[error\](.*)",err or "")]
    if started and not errors :
        return "valid",None 
    msg ="; ".join (errors )or (err or "").strip ()[:300 ]or "verifyta produced no result"
    if any (e .startswith ("syntax error")for e in errors ):
        return "syntax",msg 
    if any (e .startswith ("Unknown identifier")or e .startswith ("has no member named")for e in errors ):
        return "grounding",msg 
    return "type",msg 





def evaluate_scenario (scenario ,outputs ,model_path ):
    model_evals =[]
    for r in outputs ["results"]:
        props =[]
        for i ,text in enumerate (r ["properties"]):
            status ,error =check_property (model_path ,text )
            props .append ({"index":i ,"text":text ,
            "syntax_status":status ,"syntax_error":error })
        model_evals .append ({
        "model":{"provider":r ["provider"],"model":r ["model"],
        "reasoning_effort":r .get ("reasoning_effort")},
        "properties":props ,
        "syntax_summary":{s :sum (p ["syntax_status"]==s for p in props )
        for s in ("valid","syntax","grounding","type")},
        })

    return {
    "evaluation":"syntax (verifyta type-check against the scenario model)",
    "evaluation_date":datetime .now (timezone .utc ).isoformat (timespec ="seconds"),
    "scenario_id":scenario ["id"],
    "uppaal_model":scenario ["uppaal_model"],
    "model_evaluations":model_evals ,
    }





def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--dataset",default ="dataset")
    parser .add_argument ("--outputs",default ="outputs")
    parser .add_argument ("--eval_folder",default ="syntax-eval")
    parser .add_argument ("--exports",default ="exports")
    args =parser .parse_args ()

    if not os .path .isfile (VERIFYTA ):
        raise SystemExit (f"verifyta not found at {VERIFYTA }; set the VERIFYTA environment variable")

    os .makedirs (args .eval_folder ,exist_ok =True )
    os .makedirs (args .exports ,exist_ok =True )
    totals =defaultdict (lambda :defaultdict (int ))

    for file in sorted (os .listdir (args .outputs )):
        if not file .endswith ("_properties.json"):
            continue 
        outputs =json .load (open (os .path .join (args .outputs ,file )))
        sid =outputs ["id"]
        scenario =json .load (open (os .path .join (args .dataset ,f"{sid }.json")))
        model_path =os .path .abspath (os .path .join (args .dataset ,scenario ["uppaal_model"]))

        eval_path =os .path .join (args .eval_folder ,f"syntax_eval_{sid }.json")

        print (f"=== {sid }")
        result =evaluate_scenario (scenario ,outputs ,model_path )
        json .dump (result ,open (eval_path ,"w"),indent =2 ,ensure_ascii =False )

        for me in result ["model_evaluations"]:
            key =f"{me ['model']['provider']}::{me ['model']['model']}"
            totals [key ]["scenarios"]+=1 
            for status ,n in me ["syntax_summary"].items ():
                totals [key ][status ]+=n 
            totals [key ]["total"]+=len (me ["properties"])
            s =me ["syntax_summary"]
            print (f"  {key :45s} valid {s ['valid']}/{len (me ['properties'])}")

    summary =[]
    for key ,t in totals .items ():
        summary .append ({"model":key ,**t ,
        "valid_rate":100 *t ["valid"]/t ["total"]if t ["total"]else 0.0 })
    summary .sort (key =lambda r :-r ["valid_rate"])

    print ("\n==================== SYNTAX / GROUNDING VALIDITY ====================\n")
    print (f"{'model':45s} {'valid%':>7s} {'valid':>6s} {'syntax':>7s} {'ground':>7s} {'type':>5s} {'total':>6s}")
    for r in summary :
        print (f"{r ['model']:45s} {r ['valid_rate']:7.1f} {r ['valid']:6d} {r ['syntax']:7d} "
        f"{r ['grounding']:7d} {r ['type']:5d} {r ['total']:6d}")

    out =os .path .join (args .exports ,"syntax_summary.json")
    json .dump ({"generated_at":datetime .now (timezone .utc ).isoformat (timespec ="seconds"),
    "rankings":summary },open (out ,"w"),indent =2 )
    print (f"\nSaved → {out }\nPer-scenario results → {args .eval_folder }/")


if __name__ =="__main__":
    main ()
