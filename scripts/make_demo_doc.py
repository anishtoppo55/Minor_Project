"""Build the presentation test document: examples/demo/rainwater_harvesting.docx.

    python scripts/make_demo_doc.py

Original text written for this project (no third-party content). About 54 prose sentences in
nine paragraphs, plus a title, headings, a table and a bullet list, so the demo can show that
only prose is rewritten while the layout is kept.
"""

from __future__ import annotations

from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[1]
OUT = SEM_ROOT / "examples" / "demo" / "rainwater_harvesting.docx"

TITLE = "Rainwater Harvesting for Schools and Homes"

SECTIONS = [
    ("Why collect rainwater", [
        "Rainwater harvesting means catching the rain that falls on a roof and storing it for later use. "
        "It is one of the oldest ways people have managed water, and it is still useful today. "
        "Many towns depend on rivers or groundwater that run low during the dry months. "
        "Collecting rain during the wet season reduces the demand on those sources. "
        "It also lowers water bills, because stored rain can replace treated tap water for many tasks. "
        "A small system can be built with simple materials and maintained by the people who use it.",

        "Harvesting rain also helps the land around a building. "
        "When heavy rain runs off roofs and paved yards, it carries soil and rubbish into drains. "
        "Large volumes of runoff can flood streets and overload sewers in a short time. "
        "A storage tank holds back part of that water and releases it slowly. "
        "Any overflow can be directed into a garden or a soak pit, where it seeps into the ground. "
        "Over time this recharges the shallow groundwater that nearby wells rely on.",
    ]),
    ("How a basic system works", [
        "Every system has the same four parts: a catchment surface, gutters, a filter and a storage tank. "
        "The roof is the catchment, and metal or tiled roofs give the cleanest water. "
        "Gutters along the edge of the roof collect the water and lead it into a downpipe. "
        "Before the water reaches the tank, it passes through a mesh screen that stops leaves and insects. "
        "A first flush device then discards the first few litres of each storm, which carry most of the dust. "
        "The cleaner water that follows flows into a covered tank, where it is kept away from sunlight. "
        "A tap near the bottom of the tank makes it easy to draw water when it is needed.",

        "The size of the tank depends on the roof area, the local rainfall and the planned use. "
        "A useful rule is that each square metre of roof collects about one litre of water for every millimetre of rain. "
        "A school roof of four hundred square metres can therefore gather a large amount of water in a single wet month. "
        "Most households choose a tank that covers their needs for a few weeks rather than a whole year. "
        "Several smaller tanks can be joined together, which makes the system easier to expand later.",
    ]),
    ("Using the water safely", [
        "Harvested rainwater is suitable for many purposes without any further treatment. "
        "It can be used to water gardens, flush toilets, wash vehicles and clean floors. "
        "Drinking the water is a different matter, because roofs collect bird droppings and dust. "
        "If the water is meant for drinking, it should be boiled or passed through a proper filter first. "
        "Some schools add a simple sand filter and test the water regularly before allowing students to drink it. "
        "Clear labels on each tap help everyone understand which water is safe to drink.",

        "Good maintenance keeps the water clean and the system working for many years. "
        "Gutters and screens should be cleared before the rainy season begins. "
        "The tank needs a tight lid so that mosquitoes cannot breed inside it. "
        "Once a year, the tank should be emptied and the sediment at the bottom removed. "
        "Cracked pipes and leaking joints are cheap to repair if they are noticed early. "
        "A short checklist on the wall of the storage room makes these tasks easy to remember.",
    ]),
    ("Costs and benefits", [
        "The cost of a system depends mainly on the size and material of the tank. "
        "Plastic tanks are light and affordable, while concrete tanks last longer but take more effort to build. "
        "Gutters, pipes and screens usually make up only a small share of the total price. "
        "Because the parts are simple, local workers can install and repair them without special training. "
        "The savings on water bills often repay the cost within a few years. "
        "In places where water is delivered by truck, the payback can be much faster.",

        "The benefits go beyond money. "
        "A full tank gives a household a reserve of water during supply cuts and droughts. "
        "Schools with their own supply can keep toilets and hand-washing stations working when the mains fail. "
        "Using rain for gardens leaves more treated water for drinking and cooking. "
        "Lower runoff also means less erosion and fewer blocked drains in the neighbourhood. "
        "Together, these gains make rainwater harvesting a sensible choice for most buildings with a sound roof.",
    ]),
    ("Starting a project at school", [
        "A school project works best when students take part in every stage. "
        "They can measure the roof, record daily rainfall and calculate how much water the building could collect. "
        "Building the system teaches practical skills in measurement, planning and teamwork. "
        "Once the tank is running, students can track how much tap water the school saves each month. "
        "Sharing those results with parents often encourages families to build systems at home. "
        "In this way, a single tank can start a wider change in how a whole community values water.",
    ]),
]

TABLE = [("Part", "Purpose"), ("Roof", "Collects the rain"), ("Gutters and downpipe", "Carry water to the tank"),
         ("Mesh screen", "Stops leaves and insects"), ("First flush device", "Discards the dirtiest water"),
         ("Covered tank", "Stores clean water away from light")]
CHECKLIST = ["Clear gutters before the rains", "Check the tank lid", "Empty and clean the tank once a year",
             "Repair leaks as soon as they appear"]


def build(path: Path = OUT) -> Path:
    from docx import Document

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(TITLE, level=0)
    for heading, paragraphs in SECTIONS:
        doc.add_heading(heading, level=1)
        for text in paragraphs:
            doc.add_paragraph(text)
        if heading == "How a basic system works":
            table = doc.add_table(rows=len(TABLE), cols=2)
            table.style = "Table Grid"
            for r, (a, b) in enumerate(TABLE):
                table.cell(r, 0).text, table.cell(r, 1).text = a, b
        if heading == "Using the water safely":
            doc.add_paragraph("Maintenance checklist", style="Heading 2")
            for item in CHECKLIST:
                doc.add_paragraph(item, style="List Bullet")
    doc.save(str(path))
    return path


if __name__ == "__main__":
    print(build())
