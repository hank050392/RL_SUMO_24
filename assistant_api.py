"""Local intent selection and post-simulation interpretation."""
import json
import os
import re
from urllib.request import Request, urlopen

MODEL = os.getenv("TRAFFIC_LLM_MODEL", "qwen2.5:3b")
TOOLS = ["search", "stadium", "scale", "review", "clarify"]
PLAN = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": TOOLS},
        "roads": {"type": "string"},
        "percent": {"type": "integer", "minimum": 50, "maximum": 200},
    },
    "required": ["tool", "roads", "percent"],
}
INSTRUCTIONS = """你是台灣 SUMO 路口助理，請只選一個工具。search 搜尋單一路口，
roads 只放縣市行政區及路名，兩條路用與連接，例如臺中市南區 興大路與學府路。
附近路口不附地名時 roads 空白，不能猜測地點。stadium 載入既有棒球場散場範例。
scale 調整當前場景的車輛數，percent 是相對原始需求的百分比，增加30%填130，減少20%填80，恢復原始填100。
其他工具 percent 填100。review 解讀目前模擬結果、比較、久候或提出改善建議。
無法處理的任務（含修改行人數、真的控制號誌、多路口排序）選 clarify。"""


def chat(instruction, payload, schema):
    body = {"model": MODEL, "stream": False, "format": schema,
            "options": {"temperature": 0, "num_predict": 300},
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
    request = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        answer = json.load(response)["message"]["content"]
    result = json.loads(answer)
    if not isinstance(result, dict):
        raise ValueError("invalid answer")
    return result


def builtin(text):
    tool, roads, percent = "clarify", "", 100
    delta = re.search(r"(增加|減少|提高|降低|加|減|調到|改為)\s*(\d+)\s*[%％]", text)
    if delta and "行人" not in text:
        verb, number = delta.groups()
        percent = int(number)
        if verb in ("減少", "降低", "減"):
            percent = 100 - percent
        elif verb not in ("調到", "改為"):
            percent += 100
        tool = "scale"
    elif re.search("恢復原始|還原車流", text):
        tool = "scale"
    elif re.search("比較|等待|停等|久候|結果|為什麼|改善|分析目前|分析當前", text):
        tool = "review"
    elif "棒球場" in text:
        tool = "stadium"
    elif "附近" in text and not re.search("大學|車站|醫院|公園", text):
        tool = "search"
        roads = re.sub("^(請|幫我|搜尋|查詢|分析|模擬|附近|的)+", "", text).removesuffix("路口")
    elif re.search("[市縣]", text):
        tool = "search"
        roads = re.sub("^(請|幫我|搜尋|查詢|分析|模擬)+", "", text)
    return {"tool": tool, "roads": roads, "percent": percent}


def handle(raw):
    body = json.loads(raw)
    if not isinstance(body, dict) or not isinstance(body.get("text"), str) or not 1 <= len(body["text"]) <= 300:
        raise ValueError("請輸入 1 至 300 字的交管問題。")
    text = body["text"]
    try:
        if "metrics" in body:
            schema = {"type":"object", "properties":{"comment":{"type":"string"}}, "required":["comment"]}
            result = chat("請用繁體中文依據提供的 SUMO 資料回答問題，最多兩句。"
                          "數字由介面顯示，請只解讀趨勢和建議下一個測試。禁止捏造原因、現場狀況或宣稱執行動作。", body, schema)
            comment = result["comment"]
            if isinstance(comment, str) and comment.strip():
                return {"model": MODEL, "comment": comment[:240]}
            raise ValueError
        plan = chat(INSTRUCTIONS, body, PLAN)
        if (plan["tool"] not in TOOLS or type(plan["percent"]) is not int
                or not isinstance(plan["roads"], str) or len(plan["roads"]) > 80):
            raise ValueError
        plan["model"] = MODEL
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        if "metrics" in body:
            return {"comment": ""}
        plan = builtin(text)
    if not 50 <= plan["percent"] <= 200:
        raise ValueError("車流可調整到原始需求的 50% 至 200%。")
    return plan
