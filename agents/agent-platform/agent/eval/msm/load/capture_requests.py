import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))   # agent/
from domain.msm import agent as A, config
from domain.msm.tools import Toolbox
from domain.msm.client import MsmClient
bodies = []
orig = A.LLM.chat
def cap(self, messages, tools=None, tool_choice=None):
    bodies.append({"messages": json.loads(json.dumps(messages, ensure_ascii=False, default=str)), "tools": tools, "tool_choice": tool_choice})
    return orig(self, messages, tools, tool_choice)
A.LLM.chat = cap
ag = A.Agent(Toolbox(MsmClient()))
for q in ["Tổng quan hôm nay có gì gấp?", "Máy May3 đang ở bước nào?", "Liệt kê máy quá hạn của bộ phận LASER HOLE INSPECTION",
          "Kế hoạch MSA của máy HA-06-01 năm 2026?", "Ai là PIC của máy Test1 và email nhận cảnh báo là ai?",
          "Quy trình phán định không đạt thì phải nhập gì?", "Đổi máy Test1 sang Unused"]:
    ag.ask(q)
for k in list(ag.tb.pending): ag.tb.pending.pop(k)
json.dump(bodies, open(sys.argv[1], "w"), ensure_ascii=False)
print("captured", len(bodies))
