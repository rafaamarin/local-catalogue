"""Generate the synthetic PDFs for eval/offnasa_v1.jsonl."""

import argparse
from pathlib import Path

import pymupdf


def make_fixtures(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((54, 54), "Service classes")
        # Individual cells at fixed positions, with no ruling lines.
        rows = [
            ("ORBIT", "BAND", "MODE"),
            ("LEO", "UHF", "RELAY"),
            ("HEO", "VHF", "BURST"),
            ("GEO", "SHF", "BEACON"),
        ]
        for y, row in enumerate(rows):
            for x, cell in zip((54, 162, 270), row, strict=True):
                page.insert_text((x, 84 + 22 * y), cell)
        pdf.save(output / "service_classes.pdf", no_new_id=True)

    with pymupdf.open() as pdf:
        pages = [
            [
                "Station inventory",
                "STATION    SENSOR    CHANNEL",
                "ALPHA      RADAR     COPPER",
                "BRAVO      LIDAR     FIBER",
            ],
            [
                "Station inventory continued",
                "DELTA      SONAR     ACOUSTIC",
                "ECHO       CAMERA    RADIO",
            ],
        ]
        for lines in pages:
            page = pdf.new_page()
            page.insert_text((54, 54), "\n".join(lines), fontname="cour")
        pdf.save(output / "station_inventory.pdf", no_new_id=True)

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        # Draw across each row. Reading the left column first gives the narrative order.
        page.insert_text((54, 54), "Inspect the inlet seal.")
        page.insert_text((310, 54), "Log the result in the register.")
        page.insert_text((54, 82), "Then open the bypass valve.")
        page.insert_text((310, 82), "Then notify the duty operator.")
        pdf.save(output / "inspection_protocol.pdf", no_new_id=True)

    for version, label, filter_price, valve_price in (
        ("old", "Superseded edition", 18, 30),
        ("current", "Current edition", 24, 35),
    ):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text(
                (54, 54),
                f"Harbor supply price list\n{label}\n"
                f"The Harbor filter costs {filter_price} EUR.\n"
                f"The Harbor valve costs {valve_price} EUR.",
            )
            pdf.save(output / f"harbor_prices_{version}.pdf", no_new_id=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    make_fixtures(parser.parse_args().output)
