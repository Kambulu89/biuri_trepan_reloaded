import sys, json
if sys.argv[1]=="runenv":
    import validation.benchmark.run  # ambiente numérico da campanha
from validation.benchmark.eval_oracles_o1o2 import secondary_unit
r=secondary_unit((400,1,2,"optimized_acc"))
print(sys.argv[1], json.dumps({a:(m["accuracy"],m["fidelity"]) for a,m in r["metrics"].items()}))
