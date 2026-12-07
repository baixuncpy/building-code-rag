"""
make_sample_docs.py —— 生成一份「演示用示例条文」PDF，放进 docs/，让 Demo 一上线就有内容可检索。

重要：这份 PDF 里的条文是**演示用的示例文字**，条文号与措辞只用于跑通 RAG 流程，
      不构成任何规范引用，也不能当作工程依据。
      真正上线前请把它删掉，换成 docs/ 里 README 说的那几本标准原文。

用法：
    python scripts/make_sample_docs.py
"""

import os
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "docs", "示例条文摘录.pdf")

TITLE = "示例条文摘录（演示用，非现行规范原文）"

NOTICE = ("说明：本文件为演示 RAG 流程而编写，条文号与文字均为示例，"
          "不代表任何现行国家标准，不得作为设计或施工依据。")

CHAPTERS = [
    ("第一章  总则与术语", [
        ("1.0.1", "为统一建筑工程的防火设计方法，做到安全适用、技术先进、经济合理，"
                  "保障人身和财产安全，制定本示例条文。本条文适用于民用建筑工程的防火设计与审查。"),
        ("1.0.2", "本示例条文适用于新建、扩建和改建的民用建筑，不适用于临时性建筑、"
                  "地下铁道、地下隧道以及生产和储存易燃易爆物品的厂房和仓库。"),
        ("1.0.3", "建筑防火设计除应符合本示例条文外，尚应符合国家现行有关标准的规定；"
                  "当本条文与国家现行标准的规定不一致时，应按较严格的规定执行。"),
        ("1.0.4", "本示例条文中的耐火极限，指构件按时间—温度标准曲线进行耐火试验，"
                  "从受到火的作用时起，到失去支持能力或完整性被破坏或失去隔火作用时止的这段时间，"
                  "用小时表示，是评价构件耐火性能的基本指标。"),
    ]),
    ("第二章  总平面布局与平面布置", [
        ("2.0.1", "民用建筑的耐火等级应根据其建筑高度、使用功能、重要性和火灾扑救难度等确定，"
                  "并应符合本章有关规定；同一建筑内不同使用功能区域的耐火等级可按其中较高者确定。"),
        ("2.0.2", "一级耐火等级建筑的柱，其耐火极限不应低于 3.00h；二级耐火等级建筑的柱，"
                  "其耐火极限不应低于 2.50h。柱的耐火极限应按构件实际受力状态下的试验结果确定。"),
        ("2.0.3", "一级耐火等级建筑的梁，其耐火极限不应低于 2.00h；二级耐火等级建筑的梁，"
                  "其耐火极限不应低于 1.50h。当梁采用防火涂料保护时，涂层厚度应经计算确定。"),
        ("2.0.4", "一级耐火等级建筑的楼板，其耐火极限不应低于 1.50h；二级耐火等级建筑的楼板，"
                  "其耐火极限不应低于 1.00h。预制钢筋混凝土楼板的板缝应采用不燃材料填塞密实。"),
        ("2.0.5", "相邻两座单、多层民用建筑，当相邻外墙为不燃性墙体且无外露的可燃性屋檐，"
                  "且每面外墙上门、窗、洞口面积之和不大于该外墙面积的 5% 时，其防火间距可不限；"
                  "不满足上述条件时，应按本条文规定的间距执行。"),
        ("2.0.6", "设置在建筑内的变压器室，应采用耐火极限不低于 2.00h 的防火隔墙和 1.50h 的楼板"
                  "与其他部位分隔，隔墙上的门应采用甲级防火门，室内地面应高于室外地面 0.10 米。"),
    ]),
    ("第三章  防火分区与安全疏散", [
        ("3.0.1", "一、二级耐火等级的多层民用建筑，每个防火分区的最大允许建筑面积为 2500 平方米；"
                  "高层民用建筑为 1500 平方米。防火分区的划分应结合建筑的平面布置和防火分隔构件确定。"),
        ("3.0.2", "设置自动灭火系统的防火分区，其最大允许建筑面积可按本示例条文规定增加一倍；"
                  "局部设置时，增加的面积可按该局部面积的一倍计算，但不得超出规定的上限。"),
        ("3.0.3", "一类高层民用建筑每个防火分区的最大允许建筑面积为 1500 平方米，"
                  "当设置自动灭火系统时可为 3000 平方米；防火分区之间的分隔应采用防火墙或防火卷帘。"),
        ("3.0.4", "疏散楼梯的最小净宽度：多层住宅不应小于 1.10 米，高层住宅不应小于 1.20 米；"
                  "公共建筑内疏散楼梯的最小净宽度不应小于 1.20 米，且不应小于按百人疏散宽度指标计算的值。"),
        ("3.0.5", "建筑内的安全出口和疏散门应分散布置，且建筑内每个防火分区或一个防火分区的每个楼层，"
                  "其相邻两个安全出口以及每个房间相邻两个疏散门最近边缘之间的水平距离不应小于 5 米。"),
        ("3.0.6", "公共建筑内房间的疏散门数量应经计算确定且不应少于 2 个；"
                  "建筑面积不大于 50 平方米且经常停留人数不超过 15 人的房间，可设置 1 个疏散门。"),
        ("3.0.7", "疏散走道的最小净宽度：单层公共建筑不应小于 1.10 米，多层公共建筑不应小于 1.10 米，"
                  "高层公共建筑不应小于 1.20 米。疏散走道内不应设置影响疏散的凸出物和门槛。"),
        ("3.0.8", "建筑高度大于 33 米的住宅建筑应设置消防电梯；消防电梯的载重量不应小于 800 千克，"
                  "其行驶速度应满足从首层到顶层的运行时间不宜大于 60 秒，并应设置前室。"),
    ]),
    ("第四章  构造与结构", [
        ("4.0.1", "防火墙应直接设置在建筑的基础或框架、梁等承重结构上，框架、梁等承重结构的耐火极限"
                  "不应低于防火墙的耐火极限。防火墙应从楼地面基层隔断至梁、楼板或屋面板的底面基层。"),
        ("4.0.2", "建筑外墙采用外保温系统时，保温材料的燃烧性能不应低于 B1 级；"
                  "当采用 B1 级材料时，应在保温系统中每层设置水平防火隔离带，其宽度不应小于 300 毫米。"),
        ("4.0.3", "地下室顶板作为上部结构的嵌固部位时，顶板厚度不宜小于 180 毫米，"
                  "混凝土强度等级不宜低于 C30，并应采用双层双向配筋，配筋率不宜小于 0.25%。"),
        ("4.0.4", "框架结构中的楼电梯井道宜采用现浇混凝土结构，其混凝土强度等级不应低于 C25；"
                  "当采用砌体填充时，应沿墙高每隔 500 毫米配置拉结钢筋。"),
        ("4.0.5", "抗震设防烈度为 7 度时，多层砌体房屋的层数不宜超过 7 层，房屋总高度不宜超过 21 米，"
                  "并应按规定设置构造柱和圈梁，保证结构的整体性。"),
        ("4.0.6", "钢结构构件应根据设计使用年限和环境类别采取防火与防腐措施，"
                  "防火涂料的厚度应根据构件类型和耐火极限计算确定，涂层不得有漏涂和空鼓。"),
    ]),
]


def main() -> int:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    title_style = ParagraphStyle("t", fontName="STSong-Light", fontSize=17, leading=26,
                                 spaceAfter=8, alignment=1)
    notice_style = ParagraphStyle("n", fontName="STSong-Light", fontSize=8.5, leading=14,
                                  textColor="#666666", spaceAfter=10)
    chapter_style = ParagraphStyle("c", fontName="STSong-Light", fontSize=12.5, leading=20,
                                   spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("b", fontName="STSong-Light", fontSize=10.5, leading=19,
                                firstLineIndent=0, spaceAfter=2)

    doc = SimpleDocTemplate(OUT, pagesize=A4,
                            leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm,
                            title=TITLE, author="building-code-rag demo")

    flow = [Paragraph(TITLE, title_style), Paragraph(NOTICE, notice_style)]
    for chapter, clauses in CHAPTERS:
        flow.append(Paragraph(chapter, chapter_style))
        for no, text in clauses:
            flow.append(Paragraph(f"{no}　{text}", body_style))
        flow.append(Spacer(1, 4 * mm))

    doc.build(flow)
    total = sum(len(c) for _, c in CHAPTERS)
    print("已生成：" + OUT)
    print("共 " + str(total) + " 条示例条文。记住：上线前换成真规范。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
