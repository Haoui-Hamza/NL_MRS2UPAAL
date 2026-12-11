import json 
import os 

from dotenv import load_dotenv 
from neo4j import GraphDatabase 

HERE =os .path .dirname (os .path .abspath (__file__ ))
ROOT =os .path .abspath (os .path .join (HERE ,"..",".."))
load_dotenv (os .path .join (ROOT ,".env"),override =True )

P ,O ,E ="Pattern","Operator","Example"


def seed (s ,kg ):
    s .run (f"MATCH (n) WHERE n:{P } OR n:{O } OR n:{E } DETACH DELETE n")
    for p in kg ["patterns"]:
        s .run (f"CREATE (p:{P }) SET p = $props, p.updatedAt = datetime()",props =p )
    for o in kg ["operators"]:
        s .run (f"CREATE (o:{O }) SET o = $props, o.updatedAt = datetime()",props =o )
    for pn ,on in kg ["uses_operator"]:
        s .run (f"MATCH (p:{P } {{name:$p}}), (o:{O } {{name:$o}}) CREATE (p)-[:USES_OPERATOR]->(o)",p =pn ,o =on )
    for e in kg ["examples"]:
        props ={k :v for k ,v in e .items ()if k !="pattern"}
        s .run (f"MATCH (p:{P } {{name:$p}}) CREATE (e:{E })-[:INSTANCE_OF]->(p) SET e = $props, e.updatedAt = datetime()",
        p =e ["pattern"],props =props )


def main ():
    kg =json .load (open (os .path .join (HERE ,"kg.json")))
    drv =GraphDatabase .driver (os .getenv ("NEO4J_URI","bolt://localhost:7687"),
    auth =(os .getenv ("NEO4J_USER")or os .getenv ("NEO4J_USERNAME","neo4j"),
    os .getenv ("NEO4J_PASSWORD")))
    with drv .session ()as s :
        seed (s ,kg )
        c =s .run (f"MATCH (p:{P }) WITH count(p) AS p MATCH (o:{O }) WITH p, count(o) AS o "
        f"MATCH (e:{E }) RETURN p, o, count(e) AS e").single ()
    drv .close ()
    print (f"KG seeded: {c ['p']} patterns, {c ['o']} operators, {c ['e']} examples")


if __name__ =="__main__":
    main ()
