from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Product, QrelQuery

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _make_catalog() -> list[Product]:
    """Generate a deterministic 320-product industrial & hardware catalog (8 domains x 40 SKUs).

    Designed with realistic sibling hard negatives (differing by voltage, wattage,
    port count, IP rating, output polarity, or mounting form factor) so lexical,
    dense neural, and cross-encoder retrieval trade-offs are genuinely exercised.
    """
    items: list[dict[str, Any]] = []

    # =========================================================================
    # 1. Industrial Power Supplies (40 products)
    # =========================================================================
    psu_brands = ["MeanWell", "PhoenixGrid", "TracoCore", "DeltaRail"]
    psu_specs = [
        ("12V", "60W", "5A", "S1", "single-phase", 42.0),
        ("12V", "120W", "10A", "S1", "single-phase", 64.0),
        ("12V", "240W", "20A", "S1", "single-phase", 108.0),
        ("24V", "60W", "2.5A", "S1", "single-phase", 46.0),
        ("24V", "120W", "5A", "S1", "single-phase", 72.0),
        ("24V", "240W", "10A", "S1", "single-phase", 118.0),
        ("24V", "480W", "20A", "S1", "single-phase", 196.0),
        ("24V", "480W", "20A", "S3", "three-phase", 224.0),
        ("24V", "960W", "40A", "S3", "three-phase", 365.0),
        ("48V", "120W", "2.5A", "S1", "single-phase", 79.0),
        ("48V", "240W", "5A", "S1", "single-phase", 129.0),
        ("48V", "480W", "10A", "S3", "three-phase", 238.0),
    ]
    for i, (volt, watt, amp, phase_code, phase_name, price) in enumerate(psu_specs):
        brand = psu_brands[i % len(psu_brands)]
        items.append(
            {
                "sku": f"DRP-{volt}{watt}-{phase_code}",
                "title": f"{brand} {volt} {watt} DIN Rail Switching Power Supply ({phase_name.title()})",
                "brand": brand,
                "category": "Industrial Power Supplies",
                "description": (
                    f"Compact metal-chassis DIN-rail power supply delivering regulated {volt} DC at {amp} "
                    f"from {phase_name} AC mains. Includes overload protection, active PFC, and wide "
                    f"-25C to +70C operating envelope for factory automation panels."
                ),
                "specs": {
                    "voltage": volt,
                    "power": watt,
                    "current": amp,
                    "phase": phase_name,
                    "mount": "TS-35 DIN rail",
                    "ingress": "IP20",
                },
                "price_usd": price,
            }
        )

    # Redundant / Class I Div 2 / DC-UPS / Buffer / Enclosed power supplies (28 more -> 40 total)
    extra_psus = [
        (
            "DRP-24V240W-RED",
            "PhoenixGrid 24V 240W Redundant DIN Rail Power Supply with Integrated ORing Diode",
            "PhoenixGrid",
            "Dual-bus N+1 redundant 24V 240W DIN-rail power supply with built-in MOSFET ORing decoupling, DC-OK relay contact, and hot-swap parallel load sharing for mission-critical PLC cabinets.",
            {"voltage": "24V", "power": "240W", "feature": "N+1 redundant ORing", "mount": "DIN rail"},
            189.0,
        ),
        (
            "DRP-24V480W-RED",
            "PhoenixGrid 24V 480W Redundant DIN Rail Power Supply with Active Load Sharing",
            "PhoenixGrid",
            "High-capacity N+1 redundant 24V 480W DIN-rail supply featuring active current balancing, protective conformal coating, and zero-interruption failover on dual AC feeds.",
            {"voltage": "24V", "power": "480W", "feature": "N+1 redundant", "mount": "DIN rail"},
            289.0,
        ),
        (
            "DRP-24V120W-EX",
            "TracoCore 24V 120W Hazardous Location Class I Div 2 DIN Rail PSU",
            "TracoCore",
            "ATEX and UL Class I Division 2 certified 24V 120W DIN-rail power supply engineered for oil, gas, and petrochemical control cabinets with conformal-coated PCB.",
            {"voltage": "24V", "power": "120W", "certification": "Class I Div 2 / ATEX", "mount": "DIN rail"},
            162.0,
        ),
        (
            "DRP-24V240W-EX",
            "TracoCore 24V 240W Hazardous Location Class I Div 2 DIN Rail PSU",
            "TracoCore",
            "Explosion-zone rated Class I Div 2 and ATEX 24V 240W industrial power supply with 150% peak power boost for inductive valve actuation.",
            {"voltage": "24V", "power": "240W", "certification": "Class I Div 2 / ATEX", "mount": "DIN rail"},
            215.0,
        ),
        (
            "DCUPS-24V-20A",
            "DeltaRail 24V 20A DIN Rail DC-UPS Controller for AGM and LiFePO4 Batteries",
            "DeltaRail",
            "Uninterruptible 24V DC backup controller managing external 24V battery banks with temperature-compensated charging, USB diagnostics, and zero-drop DC bus holdover.",
            {"voltage": "24V", "current": "20A", "type": "DC-UPS controller", "mount": "DIN rail"},
            210.0,
        ),
        (
            "DCUPS-24V-10A",
            "DeltaRail 24V 10A Compact DIN Rail DC-UPS Battery Backup Module",
            "DeltaRail",
            "Slim 24V 10A industrial DC-UPS module sustaining PLC CPUs and telemetry gateways during mains brownouts with dry-contact battery health alarms.",
            {"voltage": "24V", "current": "10A", "type": "DC-UPS controller", "mount": "DIN rail"},
            148.0,
        ),
        (
            "BUF-24V-20A-CAP",
            "MeanWell 24V 20A Maintenance-Free Ultracapacitor Buffer Module",
            "MeanWell",
            "Electrolytic and ultracapacitor DIN-rail buffer module providing 250ms to 4s ride-through during brief AC sags without chemical batteries.",
            {"voltage": "24V", "current": "20A", "type": "capacitor buffer", "mount": "DIN rail"},
            175.0,
        ),
        (
            "ORING-24V-40A",
            "MeanWell 24V 40A Dual-Input DIN Rail Redundancy ORing Module",
            "MeanWell",
            "Low-loss MOSFET redundancy module combining two independent 24V DIN-rail power supplies onto one fault-tolerant control bus with dual DC-OK relays.",
            {"voltage": "24V", "current": "40A", "type": "redundancy module", "mount": "DIN rail"},
            84.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in extra_psus:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Industrial Power Supplies",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 20 more enclosed/IP67/DC-DC converter variants
    dcdc_variants = [
        ("DCDC-48T24-120W", "48V to 24V", "120W", "IP20", "DIN rail", 88.0),
        ("DCDC-48T12-120W", "48V to 12V", "120W", "IP20", "DIN rail", 86.0),
        ("DCDC-24T12-60W", "24V to 12V", "60W", "IP20", "DIN rail", 54.0),
        ("DCDC-24T5-30W", "24V to 5V", "30W", "IP20", "DIN rail", 44.0),
        ("DCDC-12T24-120W", "12V to 24V", "120W", "IP20", "DIN rail", 91.0),
        ("DCDC-24T48-240W", "24V to 48V", "240W", "IP20", "DIN rail", 134.0),
        ("IP67-12V100W-LED", "12V DC", "100W", "IP67", "chassis mount", 58.0),
        ("IP67-24V150W-LED", "24V DC", "150W", "IP67", "chassis mount", 74.0),
        ("IP67-24V240W-OUT", "24V DC", "240W", "IP67", "outdoor aluminum", 112.0),
        ("IP67-48V320W-OUT", "48V DC", "320W", "IP67", "outdoor aluminum", 149.0),
        ("ENC-5V50W-LRS", "5V DC", "50W", "IP20", "enclosed perforated", 21.0),
        ("ENC-12V150W-LRS", "12V DC", "150W", "IP20", "enclosed perforated", 29.0),
        ("ENC-24V150W-LRS", "24V DC", "150W", "IP20", "enclosed perforated", 31.0),
        ("ENC-24V350W-LRS", "24V DC", "350W", "IP20", "enclosed perforated", 45.0),
        ("ENC-48V350W-LRS", "48V DC", "350W", "IP20", "enclosed perforated", 48.0),
        ("POE-INJ-48V90W", "54V DC", "90W", "IP30", "DIN rail", 92.0),
        ("POE-INJ-48V30W", "48V DC", "30W", "IP30", "DIN rail", 52.0),
        ("SOLAR-MPPT-24V20A", "12V/24V DC", "520W", "IP32", "DIN rail", 139.0),
        ("EFUSE-24V-4CH", "24V DC", "4x10A", "IP20", "DIN rail", 118.0),
        ("EFUSE-24V-8CH", "24V DC", "8x10A", "IP20", "DIN rail", 174.0),
    ]
    for i, (sku, volt, pwr, ip, mnt, price) in enumerate(dcdc_variants):
        brand = psu_brands[i % len(psu_brands)]
        if sku.startswith("DCDC"):
            kind = "Isolated DC-DC Converter"
            desc = f"Galvanically isolated {volt} {pwr} DC-DC voltage converter for telecom racks and vehicle/mobile control panels."
        elif sku.startswith("IP67"):
            kind = "Waterproof Sealed Power Supply"
            desc = f"Fully potted {ip} dustproof and waterproof {volt} {pwr} outdoor power supply for harsh washdown and signage installations."
        elif sku.startswith("ENC"):
            kind = "Enclosed AC-DC Switching Power Supply"
            desc = f"Low-profile 1U enclosed {volt} {pwr} AC-DC power supply with screw terminals and 5G vibration resistance."
        elif sku.startswith("POE"):
            kind = "Industrial PoE++ Power Injector"
            desc = f"Hardened IEEE 802.3bt/at {pwr} gigabit Ethernet power injector supplying {volt} over Cat6 cabling to remote cameras and access points."
        elif sku.startswith("SOLAR"):
            kind = "Industrial DIN Rail MPPT Solar Charge Controller"
            desc = f"Wide-temperature MPPT solar charge controller regulating {volt} battery systems for off-grid telemetry cabinets."
        else:
            kind = "Electronic Multi-Channel Circuit Breaker"
            desc = f"Selective electronic fuse module protecting {pwr} 24V branch loads so a short circuit on one sensor never collapses the main PLC rail."
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {volt} {pwr} {kind}",
                "brand": brand,
                "category": "Industrial Power Supplies",
                "description": desc,
                "specs": {"voltage": volt, "power": pwr, "ingress": ip, "mount": mnt},
                "price_usd": price,
            }
        )

    # =========================================================================
    # 2. Industrial Networking & Gateways (40 products)
    # =========================================================================
    net_brands = ["MoxaEdge", "HirschNet", "TeltonikPro", "AdvantechLink"]
    net_items = [
        (
            "ISW-5G-UNM",
            "MoxaEdge 5-Port Unmanaged Gigabit Industrial DIN Rail Switch",
            "MoxaEdge",
            "Compact IP30 5-port 10/100/1000BaseT unmanaged Ethernet switch with redundant 12-48V DC power inputs for factory floor cabinets.",
            {"ports": "5x RJ45 1GbE", "management": "unmanaged", "poe": "no", "ingress": "IP30"},
            98.0,
        ),
        (
            "ISW-8G-UNM",
            "MoxaEdge 8-Port Unmanaged Gigabit Industrial DIN Rail Switch",
            "MoxaEdge",
            "Fanless 8-port gigabit DIN-rail Ethernet switch rated -40C to +75C with broadcast storm protection and dual DC terminal blocks.",
            {"ports": "8x RJ45 1GbE", "management": "unmanaged", "poe": "no", "ingress": "IP30"},
            135.0,
        ),
        (
            "ISW-8POE-2SFP",
            "HirschNet 8-Port Managed Industrial PoE+ Switch with 2x SFP Fiber Uplinks",
            "HirschNet",
            "Layer-2 managed DIN-rail switch with 8 IEEE 802.3at PoE+ ports (240W budget) and 2 gigabit SFP fiber uplink slots supporting VLAN, RSTP ring recovery, and SNMPv3.",
            {"ports": "8x PoE+ RJ45 + 2x SFP", "management": "L2 managed", "poe": "240W PoE+", "ingress": "IP30"},
            420.0,
        ),
        (
            "ISW-8POE-IP67",
            "HirschNet IP67 Waterproof 8-Port M12 Outdoor Industrial PoE+ Switch with SFP",
            "HirschNet",
            "Rugged sealed IP67 waterproof outdoor 8-port PoE+ Ethernet switch using vibration-proof M12 X-coded connectors and dual fiber SFP uplinks for railway, mining, and pole-mount deployments.",
            {"ports": "8x M12 PoE+ + 2x SFP", "management": "L2 managed", "poe": "240W PoE+", "ingress": "IP67"},
            790.0,
        ),
        (
            "ISW-16G-4SFP-M",
            "MoxaEdge 16-Port L2+ Managed Industrial Switch with 4x 10G SFP+ Uplinks",
            "MoxaEdge",
            "High-density industrial aggregation switch delivering 16 gigabit copper ports and 4x 10GbE SFP+ fiber cages with <20ms ring failover.",
            {"ports": "16x RJ45 + 4x 10G SFP+", "management": "L2+ managed", "poe": "no", "ingress": "IP30"},
            840.0,
        ),
        (
            "ISW-4POE-1SFP",
            "AdvantechLink 4-Port Compact Industrial PoE+ Switch with 1x SFP Slot",
            "AdvantechLink",
            "Space-saving 4-port PoE+ DIN-rail switch with single fiber uplink for roadside traffic cabinets and remote IP camera poles.",
            {"ports": "4x PoE+ RJ45 + 1x SFP", "management": "unmanaged", "poe": "120W PoE+", "ingress": "IP30"},
            215.0,
        ),
        (
            "GW-MB-RS485-1P",
            "MoxaEdge 1-Port RS-485/RS-232 Serial to Ethernet Modbus TCP Gateway",
            "MoxaEdge",
            "Protocol bridge converting legacy RS-485 Modbus RTU/ASCII serial factory machines, drives, and meters onto modern Modbus TCP Ethernet networks with 2kV serial isolation.",
            {"serial": "1x RS-232/422/485", "protocol": "Modbus RTU to Modbus TCP", "mount": "DIN rail"},
            168.0,
        ),
        (
            "GW-MB-RS485-4P",
            "MoxaEdge 4-Port RS-485 Serial Device Server and Modbus TCP Gateway",
            "MoxaEdge",
            "Multi-port industrial serial-to-Ethernet gateway integrating up to four independent RS-485 bus segments into SCADA and cloud MQTT/TCP pipelines.",
            {"serial": "4x RS-485 isolated", "protocol": "Modbus RTU/TCP + Raw TCP", "mount": "DIN rail"},
            345.0,
        ),
        (
            "GW-CAN-ETH-2P",
            "AdvantechLink Dual-Channel CANopen / J1939 to Ethernet Industrial Gateway",
            "AdvantechLink",
            "Real-time CAN bus to Ethernet converter bridging mobile machinery and battery management systems onto IP telemetry backbones.",
            {"interface": "2x CAN 2.0B + 1x GbE", "protocol": "CANopen / J1939 / TCP", "mount": "DIN rail"},
            290.0,
        ),
        (
            "GW-OPCUA-EDGE",
            "AdvantechLink Industrial Edge Protocol Gateway (Modbus/PROFINET to OPC-UA & MQTT)",
            "AdvantechLink",
            "Fanless ARM edge gateway polling legacy PLC registers and publishing TLS-encrypted OPC-UA and Sparkplug B MQTT telemetry.",
            {"protocol": "Modbus / PROFINET / OPC-UA / MQTT", "mount": "DIN rail"},
            410.0,
        ),
        (
            "RTR-5G-DUALSIM",
            "TeltonikPro Industrial 5G NR Cellular Router with Dual SIM Failover & WireGuard VPN",
            "TeltonikPro",
            "High-throughput 5G cellular gateway with automatic dual-SIM carrier failover, 4 gigabit LAN ports, GPS, and hardware-accelerated WireGuard/IPsec VPN tunnels.",
            {"cellular": "5G NR / LTE Cat20", "sim": "Dual SIM failover", "vpn": "WireGuard / IPsec / OpenVPN"},
            560.0,
        ),
        (
            "RTR-4G-LTE-DIN",
            "TeltonikPro Compact Industrial 4G LTE Cat4 Cellular Router (DIN Rail)",
            "TeltonikPro",
            "Cost-effective industrial LTE router for remote pump stations, vending kiosks, and out-of-band management with SMS alerts and OpenVPN.",
            {"cellular": "4G LTE Cat4", "sim": "Dual SIM", "vpn": "OpenVPN / IPsec"},
            185.0,
        ),
        (
            "FMC-1G-RJ45-SFP",
            "HirschNet Industrial Gigabit Copper RJ45 to Optical SFP Fiber Media Converter",
            "HirschNet",
            "Hardened 10/100/1000BaseT copper-to-fiber optical media converter accepting standard single-mode or multi-mode SFP transceivers with Link Fault Pass-Through.",
            {"conversion": "RJ45 copper to SFP optical", "speed": "1 Gbps", "mount": "DIN rail"},
            112.0,
        ),
        (
            "FMC-1G-POE-SC",
            "HirschNet Industrial PoE+ Copper to Single-Mode SC Fiber Media Converter (20km)",
            "HirschNet",
            "Long-haul 20km single-mode SC fiber converter with integrated 30W PoE+ injector for perimeter security cameras.",
            {"conversion": "PoE+ RJ45 to SM SC 20km", "speed": "1 Gbps", "mount": "DIN rail"},
            164.0,
        ),
        (
            "CAT6A-SFTP-305M-BLK",
            "HirschNet 305m Outdoor UV-Resistant Cat6A S/FTP Double-Shielded 10GbE Cable (Black)",
            "HirschNet",
            "Direct-burial and outdoor UV-jacketed 23AWG pure solid copper Cat6A S/FTP shielded Ethernet bulk spool rated for 10Gbps PoE++ runs up to 100 meters.",
            {"category_rating": "Cat6A 500MHz", "shielding": "S/FTP foil + braid", "length": "305m", "jacket": "PE outdoor UV"},
            285.0,
        ),
        (
            "CAT6-UTP-305M-GRY",
            "AdvantechLink 305m Indoor CMR Cat6 UTP Solid Copper Bulk Ethernet Cable (Gray)",
            "AdvantechLink",
            "Standard indoor riser-rated unshielded Cat6 twisted-pair bulk cable for office horizontal structured cabling.",
            {"category_rating": "Cat6 250MHz", "shielding": "UTP unshielded", "length": "305m", "jacket": "CMR PVC"},
            142.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in net_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Industrial Networking",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 24 more networking accessories / transceivers / Wi-Fi / surge protectors -> 40 total
    net_more = [
        ("SFP-1G-SX-MM", "1GBASE-SX Multi-Mode 850nm LC Fiber SFP Transceiver (550m)", "Optical SFP transceiver for short-range multi-mode OM3/OM4 fiber links in industrial switches.", {"speed": "1G", "fiber": "MMF 550m"}, 28.0),
        ("SFP-1G-LX-SM", "1GBASE-LX Single-Mode 1310nm LC Fiber SFP Transceiver (10km)", "Industrial-temp (-40C..85C) single-mode fiber SFP module for campus and plant backbones.", {"speed": "1G", "fiber": "SMF 10km"}, 39.0),
        ("SFP-1G-BIDI-20K", "1GBASE-BX BiDi Single-Strand Single-Mode SFP Module (20km)", "Bidirectional single-fiber WDM transceiver doubling fiber capacity on existing plant ducts.", {"speed": "1G", "fiber": "BiDi SMF 20km"}, 54.0),
        ("SFPP-10G-SR-MM", "10GBASE-SR Multi-Mode 850nm LC SFP+ Transceiver (300m)", "Low-power 10GbE optical SFP+ transceiver for rack-to-rack and aggregation switch uplinks.", {"speed": "10G", "fiber": "MMF 300m"}, 46.0),
        ("SFPP-10G-LR-SM", "10GBASE-LR Single-Mode 1310nm LC SFP+ Transceiver (10km)", "Long-reach 10GbE single-mode optical SFP+ transceiver with DDM digital diagnostics.", {"speed": "10G", "fiber": "SMF 10km"}, 68.0),
        ("SFPP-10G-T-30M", "10GBASE-T Copper RJ45 SFP+ Transceiver Module (30m)", "Hot-pluggable copper SFP+ transceiver adapting 10G fiber cages to Cat6A RJ45 ports.", {"speed": "10G", "media": "RJ45 Cat6A 30m"}, 74.0),
        ("WAP-IP67-WIFI6", "Outdoor IP67 Industrial Wi-Fi 6 Dual-Band Access Point", "Weatherproof IEEE 802.11ax outdoor wireless AP with PoE+ power and external N-type antenna ports.", {"standard": "Wi-Fi 6 AX3000", "ingress": "IP67"}, 315.0),
        ("WAP-DIN-CLIENT", "Compact DIN Rail Wi-Fi 6 Industrial Wireless Bridge & Client", "Fast-roaming (<50ms) wireless Ethernet bridge connecting AGVs and mobile cranes to plant Wi-Fi.", {"standard": "Wi-Fi 6", "mount": "DIN rail"}, 245.0),
        ("ETH-SURGE-POE", "Outdoor Gigabit PoE++ Ethernet Surge Arrester (10kA)", "Weatherproof gas-discharge Ethernet lightning protector safeguarding pole-mounted cameras and switches.", {"protection": "10kA surge", "speed": "1GbE PoE++"}, 38.0),
        ("ETH-ISOL-4KV", "Medical & Industrial 4kV Galvanic Ethernet Network Isolator", "Passive inline RJ45 galvanic isolator breaking ground loops between remote buildings and test benches.", {"isolation": "4kV", "speed": "1GbE"}, 64.0),
        ("M12-X-RJ45-3M", "3m Industrial M12 X-Coded Male to RJ45 Shielded Cat6A Patch Cable", "Oil-resistant PUR jacketed high-flex drag-chain Ethernet cordset for M12 industrial switches.", {"connector": "M12-X to RJ45", "length": "3m"}, 36.0),
        ("M12-D-RJ45-5M", "5m Industrial M12 D-Coded 4-Pin to RJ45 PROFINET Cable", "Green TPE jacketed 100Mbps PROFINET fieldbus cordset for PLC-to-drive links.", {"connector": "M12-D to RJ45", "length": "5m"}, 32.0),
        ("PATCH-OM4-LC-5M", "5m Armored LC-LC Duplex OM4 Multi-Mode Fiber Patch Cord", "Crush-resistant stainless-helix armored OM4 fiber jumper for industrial enclosures.", {"fiber": "OM4 Duplex LC", "length": "5m"}, 29.0),
        ("PATCH-OS2-LC-10M", "10m Outdoor Armored LC-LC Single-Mode OS2 Fiber Patch Cord", "Single-mode OS2 armored optical jumper rated for conduit and plant tray runs.", {"fiber": "OS2 Duplex LC", "length": "10m"}, 41.0),
        ("ANT-5G-MIMO-OUT", "Outdoor 4x4 MIMO 5G/LTE Omnidirectional Pole Antenna", "IP67 UV-stabilized multi-band cellular antenna boosting 5G router reception in metal warehouses.", {"bands": "600-6000MHz", "mimo": "4x4"}, 135.0),
        ("DIN-PATCH-12P", "12-Port Shielded DIN Rail RJ45 Cat6A Patch Panel", "Compact DIN-rail structured cabling termination box for neatly transitioning field cables inside cabinets.", {"ports": "12x RJ45 Cat6A", "mount": "DIN rail"}, 62.0),
        ("DIN-FIBER-12LC", "12-Port DIN Rail Fiber Optic Splice & LC Patch Box", "Dust-sealed DIN-rail optical termination enclosure with integrated splice tray.", {"ports": "12x LC duplex", "mount": "DIN rail"}, 78.0),
        ("POE-SPLIT-24V", "Industrial PoE+ to 24V DC Passive Power Splitter", "Extracts regulated 24V DC and gigabit data from IEEE 802.3at PoE+ switches to power non-PoE sensors.", {"output": "24V 20W", "mount": "DIN rail"}, 56.0),
        ("POE-EXT-IP67", "Outdoor IP67 100m Gigabit PoE+ Repeater & Extender", "PoE-powered inline Ethernet repeater extending gigabit copper and PoE+ reach to 200 meters without local AC.", {"reach": "+100m", "ingress": "IP67"}, 89.0),
        ("VPN-FW-IND-4G", "Industrial DIN Rail Hardware Firewall & IPSec Security Router", "Deep-packet Modbus/OPC-UA firewall segmenting OT factory floors from corporate IT LANs.", {"throughput": "500 Mbps", "security": "OT DPI + IPSec"}, 540.0),
        ("CONS-ETH-4P", "4-Port RS-232 Out-of-Band Serial Console Server", "SSH-accessible serial console server for remote recovery of routers, switches, and headless Linux hosts.", {"ports": "4x RS-232 RJ45", "protocol": "SSHv2"}, 295.0),
        ("LORA-GW-IP67", "Outdoor IP67 8-Channel LoRaWAN Industrial IoT Gateway (PoE + LTE)", "Multi-kilometer sub-GHz LoRaWAN base station aggregating battery-powered field sensors over PoE or LTE backhaul.", {"radio": "LoRaWAN 8ch 868/915MHz", "ingress": "IP67"}, 465.0),
        ("RS485-REP-ISO", "Industrial 3kV Isolated RS-485 Bus Repeater & Surge Protector", "Extends RS-485 fieldbus length by 1,200m and protects PLC serial ports from transient surges.", {"bus": "RS-485", "isolation": "3kV"}, 69.0),
        ("TIME-PTP-GPS", "Industrial DIN Rail NTP / IEEE 1588 PTP GPS Grandmaster Clock", "GNSS-disciplined sub-microsecond network time server synchronizing substation IEDs and industrial logs.", {"protocol": "NTP / PTPv2", "mount": "DIN rail"}, 690.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(net_more):
        brand = net_brands[i % len(net_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Industrial Networking",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 3. Sensors, PLCs & Field Automation (40 products)
    # =========================================================================
    sens_brands = ["SickWave", "IfmPulse", "OmronEdge", "TurckSense"]
    sens_items = [
        (
            "PROX-M12-PNP-4MM",
            "IfmPulse M12 Inductive Proximity Sensor (4mm Flush, PNP NO, IP67)",
            "IfmPulse",
            "Contactless stainless-steel M12 inductive proximity switch detecting ferrous and non-ferrous metal parts on conveyors at 4mm sensing distance with PNP normally-open output.",
            {"type": "inductive proximity", "thread": "M12", "range": "4mm", "output": "PNP NO", "ingress": "IP67"},
            34.0,
        ),
        (
            "PROX-M12-NPN-8MM",
            "IfmPulse M12 Inductive Proximity Sensor (8mm Non-Flush, NPN NO, IP67)",
            "IfmPulse",
            "Extended-range 8mm non-flush M12 inductive metal detector sensor with NPN sinking output and 360-degree LED status ring for automated packaging machinery.",
            {"type": "inductive proximity", "thread": "M12", "range": "8mm", "output": "NPN NO", "ingress": "IP67"},
            38.0,
        ),
        (
            "PROX-M18-PNP-12MM",
            "TurckSense M18 Inductive Proximity Sensor (12mm Non-Flush, PNP NO, IP68)",
            "TurckSense",
            "Heavy-duty IP68 washdown M18 inductive sensor detecting passing steel components up to 12mm away without physical contact.",
            {"type": "inductive proximity", "thread": "M18", "range": "12mm", "output": "PNP NO", "ingress": "IP68"},
            46.0,
        ),
        (
            "PROX-M30-PNP-22MM",
            "TurckSense M30 Long-Range Inductive Proximity Sensor (22mm, PNP NO/NC)",
            "TurckSense",
            "Large-barrel M30 inductive proximity switch for rugged heavy-industry pallet and crane end-stop metal detection at 22mm range.",
            {"type": "inductive proximity", "thread": "M30", "range": "22mm", "output": "PNP NO/NC", "ingress": "IP67"},
            59.0,
        ),
        (
            "USLV-420MA-4M",
            "SickWave Non-Contact Ultrasonic Tank Level Transmitter (0.2m-4m, 4-20mA, IP67)",
            "SickWave",
            "Acoustic ultrasonic level sensor measuring liquid and water height inside storage tanks without touching the fluid; outputs 4-20mA analog signal with temperature compensation.",
            {"type": "ultrasonic level", "range": "0.2m to 4.0m", "output": "4-20mA", "ingress": "IP67"},
            245.0,
        ),
        (
            "USLV-RS485-8M",
            "SickWave Long-Range Ultrasonic Level Gauge (0.3m-8m, Modbus RS-485, IP68)",
            "SickWave",
            "Non-contact acoustic level transmitter monitoring deep sumps, silos, and water reservoirs up to 8 meters over Modbus RTU RS-485.",
            {"type": "ultrasonic level", "range": "0.3m to 8.0m", "output": "RS-485 Modbus", "ingress": "IP68"},
            320.0,
        ),
        (
            "RADAR-80G-20M",
            "SickWave 80GHz FMCW Non-Contact Radar Level Transmitter (20m, 4-20mA/HART)",
            "SickWave",
            "High-precision 80GHz radar level gauge unaffected by steam, foam, or dust in chemical reactors and grain silos.",
            {"type": "80GHz radar level", "range": "20m", "output": "4-20mA HART", "ingress": "IP68"},
            680.0,
        ),
        (
            "PHOTO-RETR-6M",
            "OmronEdge Polarized Retroreflective Photoelectric Sensor (6m, IP67)",
            "OmronEdge",
            "Red-LED polarized optical photoelectric beam sensor detecting shiny shrink-wrapped boxes on high-speed conveyor lines with reflector.",
            {"type": "photoelectric retroreflective", "range": "6m", "output": "PNP", "ingress": "IP67"},
            68.0,
        ),
        (
            "PHOTO-BGS-400",
            "OmronEdge Background-Suppression Diffuse Photoelectric Sensor (400mm, IP67)",
            "OmronEdge",
            "Triangulation optical sensor accurately detecting dark matte or reflective objects up to 400mm while ignoring shiny conveyor backgrounds.",
            {"type": "photoelectric diffuse BGS", "range": "400mm", "output": "PNP/IO-Link", "ingress": "IP67"},
            84.0,
        ),
        (
            "LASER-TOF-10M",
            "SickWave Class-1 Laser Time-of-Flight Distance Sensor (0.1m-10m, IO-Link)",
            "SickWave",
            "Millimeter-accuracy laser distance measurement sensor for AGV positioning, roll diameter monitoring, and automated warehousing.",
            {"type": "laser ToF distance", "range": "10m", "output": "4-20mA + IO-Link", "ingress": "IP67"},
            295.0,
        ),
        (
            "TEMP-PT100-420",
            "IfmPulse PT100 RTD Temperature Probe with Integrated 4-20mA Transmitter (-50..200C)",
            "IfmPulse",
            "316L stainless-steel sanitary PT100 resistance temperature sensor with built-in linearized 4-20mA head transmitter and G1/2 process thread.",
            {"type": "PT100 RTD", "range": "-50C to +200C", "output": "4-20mA", "ingress": "IP67"},
            118.0,
        ),
        (
            "TEMP-KTYPE-DIN",
            "OmronEdge Type-K Thermocouple to 4-20mA Isolated DIN Rail Signal Conditioner",
            "OmronEdge",
            "Galvanically isolated thermocouple amplifier with cold-junction compensation converting high-heat kiln probes (0-1200C) into noise-immune 4-20mA PLC signals.",
            {"type": "thermocouple transmitter", "input": "Type-K", "output": "4-20mA", "mount": "DIN rail"},
            96.0,
        ),
        (
            "LOOP-ISO-420",
            "TurckSense 2-Channel 4-20mA Analog Current Loop Galvanic Isolator (DIN Rail)",
            "TurckSense",
            "Slim 6.2mm 3-way galvanic signal isolator eliminating ground-loop noise and protecting PLC analog input cards on 4-20mA instrumentation lines.",
            {"channels": "2x 4-20mA", "isolation": "2.5kV 3-way", "mount": "DIN rail"},
            74.0,
        ),
        (
            "PLC-COMP-16IO",
            "OmronEdge Compact DIN Rail Micro PLC (8 DI, 8 Relay DO, 2 AI, Ethernet/Modbus)",
            "OmronEdge",
            "IEC 61131-3 programmable micro-PLC with built-in Modbus TCP Ethernet, RS-485 port, and high-speed counters for standalone machine control.",
            {"io": "8 DI / 8 DO / 2 AI", "comms": "Ethernet + RS-485", "mount": "DIN rail"},
            265.0,
        ),
        (
            "PLC-MOD-32IO",
            "OmronEdge Modular Industrial PLC CPU with EtherCAT & PROFINET Support",
            "OmronEdge",
            "High-speed dual-core PLC controller supporting 1ms cycle motion control, expandable to 256 I/O points, with onboard web HMI diagnostics.",
            {"io": "expandable 256 I/O", "comms": "EtherCAT / PROFINET / OPC-UA", "mount": "DIN rail"},
            640.0,
        ),
        (
            "ENC-INC-1024",
            "TurckSense 1024 PPR Incremental Rotary Shaft Encoder (HTL/TTL, 6mm Shaft, IP65)",
            "TurckSense",
            "Optical quadrature rotary encoder tracking motor RPM, conveyor belt speed, and cut-to-length position feedback.",
            {"type": "incremental encoder", "resolution": "1024 PPR", "output": "HTL/TTL push-pull"},
            128.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in sens_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Sensors & Automation",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 24 more field automation items -> 40 total
    sens_more = [
        ("ENC-ABS-SSI-16B", "16-Bit Single-Turn Absolute Rotary Encoder (SSI / CANopen)", "Magnetic absolute encoder retaining exact angular shaft position across power cycles.", {"resolution": "16-bit", "output": "SSI/CANopen"}, 245.0),
        ("PRES-010BAR-420", "0-10 Bar Stainless Pressure Transducer (4-20mA, G1/4, IP67)", "Piezoresistive hydraulic and pneumatic pressure transmitter for pumps and compressed air lines.", {"range": "0-10 bar", "output": "4-20mA"}, 89.0),
        ("PRES-0400BAR-HYD", "0-400 Bar High-Pressure Hydraulic Transmitter (0-10V, IP67)", "Shock-resistant hydraulic manifold pressure sensor for presses and injection molding machines.", {"range": "0-400 bar", "output": "0-10V"}, 112.0),
        ("DIFF-PRES-HVAC", "0-500 Pa Differential Air Pressure Sensor for Cleanrooms & Filters", "Low-range differential air pressure transmitter detecting clogged HVAC HEPA filters and positive room pressure.", {"range": "0-500 Pa", "output": "4-20mA / 0-10V"}, 104.0),
        ("FLOW-MAG-DN25", "DN25 Electromagnetic Conductive Liquid Flow Meter (4-20mA + Pulse)", "No-moving-parts magmeter measuring cooling water and process fluid flow rates with 0.5% accuracy.", {"size": "DN25", "output": "4-20mA + Pulse"}, 490.0),
        ("FLOW-AIR-THERM", "Inline Thermal Mass Compressed Air Flow Sensor (IO-Link)", "Detects compressed air leaks and tracks pneumatic line consumption in Nm3/h.", {"media": "compressed air", "output": "IO-Link + 4-20mA"}, 365.0),
        ("VIB-MEMS-IO", "Triaxial Industrial Vibration & Bearing Health Sensor (IO-Link, IP68)", "Continuous RMS velocity and acceleration vibration monitor catching motor bearing wear before failure.", {"axes": "3-axis RMS", "output": "IO-Link"}, 275.0),
        ("LOAD-500KG-S", "500 kg Stainless S-Beam Tension/Compression Load Cell (IP67)", "Precision strain-gauge load cell for hopper weighing, crane scales, and batching systems.", {"capacity": "500 kg", "ingress": "IP67"}, 138.0),
        ("CAP-M18-LIQ-8MM", "M18 Capacitive Proximity Sensor for Plastics, Grain & Non-Metallic Liquids", "Adjustable capacitive sensor detecting fluid levels through non-metallic sight glasses and hopper walls.", {"type": "capacitive", "range": "8mm"}, 52.0),
        ("CURT-SAFE-900MM", "Type-4 Safety Light Curtain Pair (900mm Protective Height, 30mm Hand Resolution)", "OSSD dual-channel optical safety barrier halting robotic cells instantly when an operator reaches in.", {"height": "900mm", "safety": "Type 4 SIL3"}, 620.0),
        ("REL-SAFE-ESTOP", "24V Dual-Channel Emergency Stop Safety Relay (3 NO + 1 NC, SIL3/PLe)", "Force-guided safety relay monitoring E-stop mushroom buttons and guard interlock switches.", {"safety": "SIL3 / PLe", "mount": "DIN rail"}, 145.0),
        ("HMI-7IN-ETH", "7-Inch Widescreen Industrial Touch HMI Panel (IP65 Front, Modbus/OPC-UA)", "High-brightness capacitive operator panel visualizing PLC alarms, trends, and recipe controls.", {"screen": "7-inch 1024x600", "comms": "Ethernet + RS-485"}, 395.0),
        ("HMI-10IN-ETH", "10.1-Inch Industrial Capacitive Touch HMI with Dual Ethernet & VNC", "Rugged operator interface terminal supporting remote VNC monitoring and SD card data logging.", {"screen": "10.1-inch 1280x800", "comms": "2x Ethernet"}, 580.0),
        ("IOL-MSTR-8P", "8-Port IP67 Field-Mount IO-Link Master with PROFINET & MQTT", "Collects smart diagnostic data from up to 8 IO-Link field sensors directly into PLC and cloud analytics.", {"ports": "8x M12 IO-Link", "ingress": "IP67"}, 430.0),
        ("SSR-3PH-40A", "3-Phase 40A Zero-Cross Solid State Relay with Integrated Heatsink", "Silent, wear-free DIN-rail solid-state contactor switching industrial heating elements rapidly.", {"rating": "3-phase 40A 480VAC", "mount": "DIN rail"}, 94.0),
        ("VFD-2.2KW-3PH", "2.2kW (3HP) Compact Sensorless Vector VFD Motor Inverter (400V 3-Phase)", "Variable frequency drive with built-in Modbus RS-485 controlling conveyor and pump motor speed smoothly.", {"power": "2.2kW", "input": "400V 3-phase"}, 268.0),
        ("STEP-DRV-CL", "Closed-Loop NEMA 23/24 Stepper Motor Driver with Encoder Feedback", "Eliminates lost steps on CNC axes and pick-and-place gantries with stall detection and silent microstepping.", {"current": "6A max", "feedback": "closed-loop"}, 115.0),
        ("SOL-VALVE-52-24V", "5/2-Way Pneumatic Solenoid Valve (G1/4, 24V DC Coil, IP65)", "Fast-response directional air valve actuating double-acting pneumatic cylinders.", {"ports": "G1/4 5/2-way", "coil": "24V DC"}, 42.0),
        ("TOWER-LED-3SEG", "3-Tier Red/Amber/Green Industrial Andon Stack Light with 90dB Buzzer", "24V LED machine status beacon signaling production run, starve, and fault conditions across factory aisles.", {"voltage": "24V DC", "buzzer": "90dB"}, 68.0),
        ("CT-SPLIT-200A", "200A Split-Core AC Current Transformer (0-5A / 4-20mA) for Energy Submetering", "Clamp-on current sensor retrofitting over live motor feeders without disconnecting busbars.", {"range": "200A AC", "type": "split-core"}, 49.0),
        ("PWR-MTR-3PH-MB", "DIN Rail 3-Phase Power Quality & kWh Energy Meter (Modbus RS-485)", "Tracks voltage, current, power factor, harmonics, and kWh per machine over Modbus RTU.", {"phases": "3-phase", "comms": "Modbus RS-485"}, 132.0),
        ("BARCODE-FIX-2D", "Fixed-Mount Industrial 2D DataMatrix & QR Barcode Scanner (Ethernet/TCP)", "High-speed vision code reader verifying laser-etched serial codes on moving assembly pallets.", {"codes": "1D/2D DataMatrix/QR", "ingress": "IP65"}, 540.0),
        ("REL-8CH-DIN", "8-Channel 24V Plug-In Electromechanical Interface Relay Module (DIN Rail)", "Pre-wired relay interface strip isolating PLC transistor outputs from 250VAC inductive loads.", {"channels": "8x SPDT 6A", "coil": "24V DC"}, 58.0),
        ("TERM-DIST-24V", "16-Way Push-In DIN Rail 24V Potential Distribution Terminal Block", "Tool-free spring-cage distribution block splitting 24V DC power and 0V common cleanly across cabinet sensors.", {"ways": "16-way", "mount": "DIN rail"}, 24.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(sens_more):
        brand = sens_brands[i % len(sens_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Sensors & Automation",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 4. Thermal Management & Enclosures (40 products)
    # =========================================================================
    enc_brands = ["RittalShield", "StegoTherm", "HoffmanVault", "FiboxCase"]
    enc_items = [
        (
            "HTR-DIN-150W-PTC",
            "StegoTherm 150W DIN Rail Anti-Condensation PTC Cabinet Heater",
            "StegoTherm",
            "Self-regulating touch-safe PTC enclosure heater preventing cold-weather moisture condensation, frost, and PCB corrosion inside outdoor electrical and telecom cabinets.",
            {"power": "150W", "voltage": "110-250V AC", "mount": "DIN rail", "purpose": "anti-condensation"},
            74.0,
        ),
        (
            "HTR-DIN-400W-FAN",
            "StegoTherm 400W Fan-Assisted DIN Rail Enclosure Heater for Sub-Zero Cabinets",
            "StegoTherm",
            "Forced-air convection cabinet heater rapidly circulating warm dry air inside large outdoor automation panels to prevent winter dew and freezing.",
            {"power": "400W", "airflow": "fan-assisted", "mount": "DIN rail", "purpose": "anti-condensation"},
            132.0,
        ),
        (
            "HYGRO-DIN-24V",
            "StegoTherm DIN Rail Electronic Hygrostat & Humidity Controller (40-90% RH)",
            "StegoTherm",
            "Automatic relative-humidity switch energizing cabinet heaters or filter fans whenever internal enclosure moisture crosses critical dew-point thresholds.",
            {"range": "40-90% RH", "mount": "DIN rail", "function": "condensation control"},
            68.0,
        ),
        (
            "THERM-DIN-DUAL",
            "StegoTherm Dual-Contact DIN Rail Thermostat (NC Heater + NO Cooling Fan)",
            "StegoTherm",
            "Compact bimetallic dual thermostat independently triggering enclosure heating below 5C and cabinet cooling fans above 35C.",
            {"contacts": "1x NC + 1x NO", "mount": "DIN rail"},
            49.0,
        ),
        (
            "NEMA4X-403020-SS",
            "HoffmanVault 400x300x200mm NEMA 4X 316 Stainless Steel Wall Enclosure",
            "HoffmanVault",
            "Corrosion-proof IP66 / NEMA 4X 316L stainless-steel control box with seamless polyurethane gasket and galvanized mounting subpanel for coastal and food-grade washdown zones.",
            {"dimensions": "400x300x200mm", "material": "316L stainless", "rating": "NEMA 4X / IP66"},
            345.0,
        ),
        (
            "NEMA4X-604025-SS",
            "HoffmanVault 600x400x250mm NEMA 4X 316 Stainless Steel Control Cabinet",
            "HoffmanVault",
            "Medium-format washdown-rated 316 stainless enclosure with quarter-turn sanitary latches and removable gland plate.",
            {"dimensions": "600x400x250mm", "material": "316L stainless", "rating": "NEMA 4X / IP66"},
            495.0,
        ),
        (
            "JBOX-IP66-281913-PC",
            "FiboxCase 280x190x130mm IP66/IK08 Polycarbonate Outdoor Junction Box",
            "FiboxCase",
            "UV-stabilized non-conductive polycarbonate outdoor enclosure transparent to Wi-Fi and LoRa RF signals, ideal for pole-mounted telemetry nodes.",
            {"dimensions": "280x190x130mm", "material": "polycarbonate", "rating": "IP66 / IK08"},
            56.0,
        ),
        (
            "JBOX-IP67-181310-WIN",
            "FiboxCase 180x130x100mm IP67 Hinged Polycarbonate Box with Clear Window Door",
            "FiboxCase",
            "Weatherproof transparent-lid field box allowing visual inspection of indicator LEDs, meters, and breakers without opening the gasketed door.",
            {"dimensions": "180x130x100mm", "material": "polycarbonate clear lid", "rating": "IP67"},
            48.0,
        ),
        (
            "COOL-PELT-100W",
            "RittalShield 100W Solid-State Thermoelectric Peltier Enclosure Cooler (24V DC, IP66)",
            "RittalShield",
            "Compressor-free, refrigerant-free Peltier cabinet air conditioner cooling sealed outdoor electronics boxes below ambient temperature in dusty factories.",
            {"cooling": "100W Peltier", "voltage": "24V DC", "rating": "IP66 / NEMA 4X"},
            520.0,
        ),
        (
            "COOL-AC-1000W",
            "RittalShield 1000W Side-Mount Industrial Cabinet Air Conditioner (230V)",
            "RittalShield",
            "Closed-loop compressor cooling unit rejecting VFD and PLC heat from sealed control cabinets while keeping airborne oil mist and dust outside.",
            {"cooling": "1000W compressor", "voltage": "230V AC", "rating": "IP54"},
            1390.0,
        ),
        (
            "FAN-FLT-24V-120",
            "StegoTherm 120x120mm IP54 24V DC Enclosure Filter Fan Kit (65 m3/h)",
            "StegoTherm",
            "Tool-free snap-in cabinet exhaust fan with washable G4 dust filter mat for ventilated control panels.",
            {"size": "120x120mm", "voltage": "24V DC", "airflow": "65 m3/h", "rating": "IP54"},
            64.0,
        ),
        (
            "FAN-FLT-230V-250",
            "RittalShield 250x250mm IP54 230V AC High-Flow Cabinet Filter Fan (240 m3/h)",
            "RittalShield",
            "High-volume panel intake fan paired with matching louver exhaust grille to cool multi-drive electrical enclosures.",
            {"size": "250x250mm", "voltage": "230V AC", "airflow": "240 m3/h", "rating": "IP54"},
            118.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in enc_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Enclosures & Thermal",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 28 more enclosure/thermal products -> 40 total
    enc_more = [
        ("HTR-DIN-50W-PTC", "50W Compact DIN Rail Anti-Condensation Heater", "Small touch-safe enclosure heater protecting compact pole boxes and junction cabinets from winter dew.", {"power": "50W", "mount": "DIN rail"}, 42.0),
        ("HTR-DIN-250W-FAN", "250W Fan-Assisted DIN Rail Cabinet Heater (24V/120V)", "Compact convection heater keeping industrial cameras and control relays dry during overnight temperature drops.", {"power": "250W", "mount": "DIN rail"}, 108.0),
        ("CAB-CS-504021", "500x400x210mm Powder-Coated Carbon Steel Wall Cabinet (IP66)", "General-purpose RAL7035 sheet-steel industrial control enclosure with mounting plate.", {"material": "carbon steel", "rating": "IP66"}, 145.0),
        ("CAB-CS-806030", "800x600x300mm Powder-Coated Steel Industrial Wall Cabinet (IP66)", "Spacious dual-lock steel control panel cabinet accommodating PLCs, VFDs, and DIN power buses.", {"material": "carbon steel", "rating": "IP66"}, 265.0),
        ("CAB-FL-180805", "1800x800x500mm Free-Standing Bayable Industrial Floor Cabinet (IP55)", "Heavy-duty welded frame floor-standing switchgear cabinet with plinth and removable side walls.", {"dimensions": "1800x800x500mm", "rating": "IP55"}, 980.0),
        ("JBOX-ALU-221208", "220x120x80mm Die-Cast Aluminum EMI-Shielded IP66 Box", "Rugged cast aluminum enclosure blocking radio-frequency interference around sensitive instrumentation.", {"material": "die-cast aluminum", "rating": "IP66"}, 62.0),
        ("JBOX-GRP-403020", "400x300x200mm Fiberglass Reinforced Polyester NEMA 4X Box", "Chemical-resistant GRP enclosure ideal for wastewater treatment plants and battery storage rooms.", {"material": "fiberglass GRP", "rating": "NEMA 4X"}, 178.0),
        ("COOL-PELT-200W", "200W Side-Mount Thermoelectric Peltier Cooler (24V DC, IP66)", "Higher-capacity solid-state Peltier cooling unit for sealed outdoor telecom and kiosk cabinets.", {"cooling": "200W Peltier", "rating": "IP66"}, 740.0),
        ("HEX-AIR2AIR-35W", "35W/K Sealed Air-to-Air Aluminum Cabinet Heat Exchanger", "Closed-loop passive plate heat exchanger transferring internal heat outward without ambient dust ingress.", {"capacity": "35W/K", "rating": "IP55"}, 420.0),
        ("FAN-ROOF-400M3", "Roof-Mount Industrial Cabinet Exhaust Fan Unit (400 m3/h, IP54)", "Top-mounted centrifugal extraction fan pulling rising hot air directly off high-power drives.", {"airflow": "400 m3/h", "mount": "roof"}, 185.0),
        ("VENT-BREATH-M12", "IP68 ePTFE Pressure-Equalization Breather Drain Vent (M12, Pack of 5)", "Hydrophobic membrane vent equalizing barometric pressure to stop gasket vacuum leaks and condensation inside outdoor boxes.", {"thread": "M12", "rating": "IP68"}, 34.0),
        ("GLAND-M20-EMC", "Nickel-Plated Brass EMC Shielded M20 Cable Gland (IP68, Pack of 10)", "360-degree braided-shield grounding cable glands keeping VFD motor noise sealed inside panels.", {"thread": "M20", "rating": "IP68 EMC"}, 46.0),
        ("GLAND-M25-NYL", "IP68 Strain-Relief Polyamide M25 Cable Gland Kit (Pack of 20)", "Weatherproof nylon cable entry glands with locknuts for 13-18mm outer-diameter cables.", {"thread": "M25", "rating": "IP68"}, 28.0),
        ("LED-CAB-24V-PIR", "24V Magnetic LED Enclosure Work Light with Motion Sensor", "Snap-in cabinet interior strip lamp automatically illuminating electrical panels when the door opens.", {"voltage": "24V DC", "sensor": "PIR motion"}, 54.0),
        ("DIN-RAIL-35-1M", "Slotted 35x7.5mm Zinc-Plated Steel TS-35 DIN Rail (10-Pack, 1m)", "Standard IEC 60715 mounting rails for power supplies, relays, terminals, and industrial switches.", {"profile": "TS-35x7.5", "length": "1m x 10"}, 44.0),
        ("DUCT-SLAT-4060", "40x60mm Halogen-Free Slotted PVC Control Panel Wiring Duct (2m x 4)", "Flame-retardant wireway troughs routing control and sensor cabling neatly inside electrical cabinets.", {"size": "40x60mm", "material": "halogen-free"}, 48.0),
        ("POLE-MNT-400", "Stainless Steel Pole Mounting Bracket Kit for 300-400mm Enclosures", "Band-clamp mounting rails securing outdoor NEMA 4X and polycarbonate boxes onto round streetlight poles.", {"material": "304 stainless", "width": "400mm"}, 52.0),
        ("RAIN-HOOD-4020", "316 Stainless Steel Rain & Sun Shield Canopy (400x200mm)", "Sloped drip hood reducing direct solar heat gain and shedding water away from outdoor enclosure door gaskets.", {"material": "316 stainless", "fit": "400x200mm"}, 68.0),
        ("DESICC-DIN-500G", "Rechargeable Indicating Silica Gel Cabinet Desiccant Cartridge", "Passive moisture absorber with color-changing saturation window for unpowered junction boxes.", {"weight": "500g", "purpose": "moisture absorption"}, 26.0),
        ("DOOR-SW-NCNO", "Enclosure Door Interlock Limit Switch (1 NO + 1 NC)", "Detects cabinet door opening to trigger panel lighting, HVAC interlocks, or tamper security alarms.", {"contacts": "1NO+1NC", "mount": "snap-in"}, 22.0),
        ("FLTR-MAT-G4-120", "Replacement G4 Synthetic Filter Mats for 120mm Fans (Pack of 10)", "Washable progressive-density dust mats maintaining airflow across cabinet intake grilles.", {"size": "120x120mm", "grade": "G4"}, 19.0),
        ("TEMP-DISP-DIN", "DIN Rail Digital Temperature & Humidity Panel Monitor with Alarm Relay", "Live dual-readout LED monitor logging cabinet thermal peaks and switching external warning relays.", {"measure": "temp + RH%", "mount": "DIN rail"}, 79.0),
        ("GROUND-BAR-12P", "12-Terminal Copper Protective Earth (PE) Grounding Busbar with Insulators", "High-conductivity copper ground bar bonding cabinet doors, shields, and surge arresters to earth.", {"terminals": "12-way", "material": "electrolytic copper"}, 29.0),
        ("KEY-LOCK-IP65", "IP65 Quarter-Turn Keyed Compression Latch Replacement Kit", "Vibration-tight compression door handle compressing enclosure gaskets uniformly.", {"rating": "IP65", "type": "compression latch"}, 31.0),
        ("POCKET-DOC-A4", "Self-Adhesive A4 Metal Wiring Schematic Pocket for Cabinet Doors", "Durable inside-door holder storing printed electrical schematics and maintenance checklists.", {"size": "A4", "material": "powder-coated steel"}, 24.0),
        ("SUNSHIELD-6025", "Aluminum Double-Wall Solar Heat Shield Kit for 600x250mm Cabinets", "Ventilated aluminum thermal skin cutting solar radiation load inside outdoor roadside cabinets by up to 40%.", {"fit": "600x250mm", "material": "aluminum"}, 114.0),
        ("FAN-TRAY-19-3F", "19-Inch 1U Rackmount 3-Fan Thermostat Cooling Tray (230V)", "Low-noise rack airflow module with digital temperature trigger for wall-mounted network cabinets.", {"size": "19-inch 1U", "fans": "3x 120mm"}, 109.0),
        ("SEAL-ENTRY-16C", "IP66 Split-Frame Multi-Cable Transit Entry Plate (16 Pre-Terminated Cables)", "Modular rubber grommet frame routing pre-connectorized Ethernet and sensor cables without cutting plugs.", {"capacity": "16 cables", "rating": "IP66"}, 86.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(enc_more):
        brand = enc_brands[i % len(enc_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Enclosures & Thermal",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 5. Workstation Docks, Peripherals & Ergonomics (40 products)
    # =========================================================================
    desk_brands = ["CalDigitPro", "AnkerForge", "KeychronLab", "LogiErgo"]
    desk_items = [
        (
            "TB4-DOCK-96W-DUAL",
            "CalDigitPro Thunderbolt 4 Pro Dock (96W Host Charging, Dual 4K60, 2.5GbE)",
            "CalDigitPro",
            "Single-cable Thunderbolt 4 workstation hub with 96W USB-C power delivery, 2.5Gbps Ethernet, UHS-II SD reader, and dual 4K60 DisplayPort/Thunderbolt monitor outputs.",
            {"interface": "Thunderbolt 4", "power_delivery": "96W", "displays": "Dual 4K 60Hz", "ethernet": "2.5GbE"},
            299.0,
        ),
        (
            "USBC-HUB-100W-11P",
            "AnkerForge 11-in-1 USB-C Portable Hub (100W Pass-Through, HDMI 4K60, 1GbE)",
            "AnkerForge",
            "Travel-sized aluminum USB-C multiport adapter adding HDMI, gigabit Ethernet, SD/microSD slots, and USB-A ports to thin laptops.",
            {"interface": "USB-C 10Gbps", "power_delivery": "100W pass-through", "displays": "Single 4K 60Hz"},
            68.0,
        ),
        (
            "KVM-2PC-4K120-USBC",
            "CalDigitPro 2-Host Dual-Monitor 4K120 KVM Switch with USB-C PD & Shared Peripherals",
            "CalDigitPro",
            "Desktop KVM switch letting two laptops or workstations share one ultrawide or dual 4K monitor, mechanical keyboard, mouse, and webcam at the push of a button with EDID emulation.",
            {"hosts": "2 computers (USB-C + DP/HDMI)", "video": "4K 120Hz / ultrawide", "usb": "4x USB 3.2 shared"},
            249.0,
        ),
        (
            "KVM-4PC-4K60-DP",
            "CalDigitPro 4-Port DisplayPort 1.4 4K60 Desktop KVM Switch",
            "CalDigitPro",
            "Four-computer DisplayPort KVM switch with hotkey and wired remote switching for engineering benches and multi-OS test rigs.",
            {"hosts": "4 computers", "video": "DP 1.4 4K 60Hz", "usb": "4x USB 3.0"},
            310.0,
        ),
        (
            "GAN-140W-USBC-4P",
            "AnkerForge 140W 4-Port USB-C PD 3.1 GaN Fast Wall Charger (3x USB-C + 1x USB-A)",
            "AnkerForge",
            "Compact gallium-nitride power brick replacing bulky laptop adapters; delivers up to 140W single-port PD 3.1 to charge a 16-inch MacBook Pro, smartphone, and tablet simultaneously.",
            {"power": "140W PD 3.1", "ports": "3x USB-C + 1x USB-A", "tech": "GaN"},
            89.0,
        ),
        (
            "GAN-65W-USBC-3P",
            "AnkerForge 65W Ultra-Slim 3-Port USB-C GaN Travel Charger",
            "AnkerForge",
            "Pocket-sized foldable-prong 65W GaN adapter powering ultrabooks and phones while traveling.",
            {"power": "65W PD 3.0", "ports": "2x USB-C + 1x USB-A", "tech": "GaN"},
            42.0,
        ),
        (
            "GAN-240W-DESK-6P",
            "AnkerForge 240W 6-Port GaN Desktop USB-C Charging Station",
            "AnkerForge",
            "High-output desktop AC charging tower with dual 140W/100W USB-C ports powering two developer laptops and four mobile devices simultaneously.",
            {"power": "240W total", "ports": "4x USB-C + 2x USB-A", "tech": "GaN desktop"},
            139.0,
        ),
        (
            "KB-MECH-75-LP-WL",
            "KeychronLab 75% Low-Profile Wireless Mechanical Keyboard (QMK/VIA, Hot-Swap)",
            "KeychronLab",
            "CNC aluminum 75% wireless mechanical keyboard with tactile brown low-profile switches, 2.4GHz + 3-host Bluetooth switching, and open-source QMK/VIA remapping.",
            {"layout": "75% ANSI", "switches": "hot-swap tactile brown", "connectivity": "2.4GHz / BT 5.1 / USB-C"},
            149.0,
        ),
        (
            "KB-SPLIT-ERGO-QMK",
            "KeychronLab Split Columnar Ergonomic Mechanical Keyboard with Tenting Kit",
            "KeychronLab",
            "Two-piece tented ergonomic split keyboard reducing ulnar deviation and wrist pronation during long software engineering sessions.",
            {"layout": "split ergonomic", "firmware": "QMK/VIA", "connectivity": "USB-C / BT"},
            229.0,
        ),
        (
            "MS-VERT-ERGO-WL",
            "LogiErgo 57-Degree Vertical Ergonomic Wireless Mouse (Multi-Device, Silent Click)",
            "LogiErgo",
            "Handshake-angle vertical wireless mouse engineered to relieve forearm twisting and carpal wrist strain with 3-device Easy-Switch pairing.",
            {"angle": "57-degree vertical", "dpi": "4000 DPI", "connectivity": "Bolt 2.4GHz / Bluetooth"},
            95.0,
        ),
        (
            "MS-TRACK-THUMB-WL",
            "LogiErgo Precision Wireless Thumb Trackball Mouse (20-Degree Tilt)",
            "LogiErgo",
            "Stationary thumb-controlled trackball mouse ideal for cramped lab desks and repetitive-strain prevention.",
            {"type": "thumb trackball", "connectivity": "2.4GHz / Bluetooth"},
            84.0,
        ),
        (
            "DP14-AOC-15M",
            "CalDigitPro 15m Active Optical DisplayPort 1.4 Cable (8K60 / 4K144)",
            "CalDigitPro",
            "Zero-loss fiber-optic DisplayPort 1.4 cable driving uncompressed high-refresh 4K144 monitors from noisy workstations located in another room.",
            {"standard": "DP 1.4 32.4Gbps", "length": "15m", "type": "active optical"},
            92.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in desk_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Workstation & Peripherals",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 28 more workstation/peripheral items -> 40 total
    desk_more = [
        ("TB4-CBL-2M-240W", "2m Certified Thunderbolt 4 / USB4 Cable (40Gbps, 240W EPR)", "Active braided 2-meter Thunderbolt 4 cable supporting 8K video, PCIe tunneling, and 240W charging.", {"speed": "40Gbps", "power": "240W"}, 54.0),
        ("USBC-CBL-2M-240W", "2m Silicone Soft-Touch USB-C to USB-C 240W PD 3.1 Charging Cable", "Tangle-free high-wattage USB-C cable with E-Marker chip for 140W-240W GaN bricks.", {"power": "240W", "length": "2m"}, 19.0),
        ("TB4-ENCL-NVME", "Fanless Aluminum USB4 / Thunderbolt NVMe M.2 40Gbps SSD Enclosure", "Tool-free heatsink SSD enclosure achieving 3,100 MB/s external scratch-disk speeds.", {"speed": "40Gbps", "form": "M.2 2280"}, 98.0),
        ("PBANK-27K-140W", "27,650mAh 140W Airline-Safe USB-C Laptop Power Bank with OLED Display", "TSA-compliant high-wattage portable battery recharging MacBooks and handheld rigs in the field.", {"capacity": "99.5Wh", "output": "140W PD 3.1"}, 149.0),
        ("MON-ARM-HD-38", "Heavy-Duty Gas-Spring Monitor Arm for 34-49 Inch Ultrawide Displays", "Desk-clamp articulated aluminum arm supporting up to 18kg curved ultrawide screens with cable channels.", {"capacity": "18 kg", "vesa": "75/100mm"}, 129.0),
        ("MON-ARM-DUAL-27", "Dual-Screen Pneumatic VESA Monitor Mount (Up to Two 32-Inch Displays)", "Independent gas-spring arms aligning two coding monitors cleanly above desk level.", {"screens": "2x up to 32-inch", "vesa": "75/100mm"}, 145.0),
        ("WEBCAM-4K-HDR", "4K 30fps Sony STARVIS USB-C Conference Webcam with Privacy Shutter", "Low-light auto-framing HDR webcam with dual beamforming microphones for remote engineering calls.", {"resolution": "4K 30fps", "interface": "USB-C"}, 159.0),
        ("MIC-USB-XLR-DYN", "Broadcast Dynamic USB-C / XLR Desk Microphone with Shock Mount", "Cardioid dynamic vocal microphone rejecting mechanical keyboard clatter and room echo during calls.", {"capsule": "dynamic cardioid", "interface": "USB-C + XLR"}, 128.0),
        ("HDST-ANC-DUAL", "Bluetooth + USB-C Dongle Active Noise-Cancelling Office Headset", "All-day memory-foam wireless headset with flip-to-mute boom mic and multipoint laptop/phone pairing.", {"anc": "hybrid ANC", "mic": "noise-cancelling boom"}, 189.0),
        ("SPKR-CONF-360", "Portable 360-Degree USB-C / Bluetooth Conference Speakerphone", "Full-duplex echo-cancelling puck speakerphone for huddle rooms and home offices.", {"mics": "6-mic array", "connectivity": "USB-C / BT"}, 119.0),
        ("LIGHT-BAR-MON", "Asymmetric LED Monitor Light Bar with Wireless Rotary Dimmer Puck", "Glare-free desk illumination clamping atop curved or flat monitors without screen reflection.", {"cri": "Ra>95", "control": "wireless puck"}, 86.0),
        ("KB-TKL-80-SILENT", "Tenkeyless 80% Gasket-Mount Mechanical Keyboard (Silent Linear Switches)", "Acoustic foam-damped aluminum TKL keyboard tuned for quiet open-office typing.", {"layout": "80% TKL", "switches": "silent linear"}, 164.0),
        ("KB-FULL-100-WL", "Full-Size 108-Key Wireless Mechanical Keyboard with Numpad (BT + 2.4GHz)", "Full-layout developer and finance keyboard featuring dedicated calculator and media keys.", {"layout": "100% full-size", "connectivity": "2.4GHz / BT"}, 138.0),
        ("NUMPAD-QMK-WL", "Wireless Programmable Mechanical Numpad & Macro Pad with Rotary Knob", "Standalone 20-key QMK macro pad accelerating CAD shortcuts, spreadsheet entry, and audio control.", {"keys": "20 + encoder", "firmware": "QMK/VIA"}, 59.0),
        ("MS-PROD-MAG-WL", "Precision Wireless Productivity Mouse with MagSpeed Electromagnetic Wheel", "Ergonomic sculpted mouse with thumb horizontal scroll wheel and 8000 DPI glass-tracking sensor.", {"dpi": "8000 DPI", "scroll": "MagSpeed + thumb wheel"}, 99.0),
        ("MAT-DESK-WOOL", "900x400mm Merino Felt & Natural Cork Anti-Slip Desk Mat", "Acoustic desk pad dampening keyboard resonance and protecting wooden worktops.", {"size": "900x400mm", "material": "felt + cork"}, 38.0),
        ("STAND-LAP-ALU", "Foldable Ventilated CNC Aluminum Laptop Riser Stand", "Elevates 13-17 inch laptops to eye level while improving bottom intake airflow.", {"material": "CNC aluminum", "fit": "13-17 inch"}, 34.0),
        ("HDMI21-AOC-10M", "10m Active Optical HDMI 2.1 Ultra High Speed Cable (48Gbps 4K120/8K60)", "Directional fiber-optic HDMI 2.1 cable eliminating signal dropouts on long conference-room runs.", {"standard": "HDMI 2.1 48Gbps", "length": "10m"}, 72.0),
        ("USB3-HUB-7P-PWR", "7-Port Powered Industrial-Grade Metal USB 3.2 Gen 2 Hub (10Gbps, 60W PSU)", "Self-powered steel desk hub with individual port power switches for dev boards, probes, and drives.", {"ports": "7x USB 3.2 10Gbps", "power": "60W external"}, 79.0),
        ("NIC-USBC-5GBE", "USB-C to 5GbE Multi-Gigabit Aluminum Ethernet Adapter", "Realtek-based 5Gbps/2.5Gbps/1Gbps Ethernet dongle unlocking fast NAS transfers from laptops.", {"speed": "5GbE", "interface": "USB-C"}, 56.0),
        ("CAPT-HDMI-4K60", "Driverless USB-C 4K60 HDR Video Capture Card with Zero-Latency Passthrough", "UVC hardware HDMI capture dongle for product demos, BIOS troubleshooting, and live streaming.", {"capture": "4K60 / 1080p240", "interface": "USB-C"}, 144.0),
        ("DOCK-USBC-TRIPLE", "DisplayLink USB-C Triple-4K Docking Station for M1/M2/M3 MacBooks & Windows", "Bypasses single-external-display laptop limits to drive three independent 4K60 monitors over one cable.", {"displays": "Triple 4K60", "power_delivery": "100W"}, 239.0),
        ("YUBI-FIDO2-USBC", "Hardware FIDO2 / WebAuthn & SSH PIV USB-C Security Key (IP68)", "Phishing-resistant cryptographic token securing GitHub, AWS, and SSH production logins.", {"protocols": "FIDO2 / PIV / OpenPGP", "interface": "USB-C + NFC"}, 58.0),
        ("PRIV-FILT-16", "Magnetic 16-Inch Laptop Privacy Screen Filter (60-Degree Viewing Cone)", "Snap-on microlouver screen shield blocking shoulder surfing on flights and coworking spaces.", {"fit": "16-inch 16:10", "mount": "magnetic"}, 46.0),
        ("CLAMP-PWR-DESK", "Edge-Mount Desk Power Strip (4x AC Outlets + 65W USB-C PD)", "Clamps directly to desk edge putting surge-protected AC sockets and fast USB-C charging within reach.", {"outlets": "4x AC + 2x USB-C", "power": "65W PD"}, 52.0),
        ("FOOTREST-ERGO", "Adjustable Tilt Anti-Slip Ergonomic Under-Desk Footrest", "Supports lower-leg circulation and neutral lumbar posture during seated desk work.", {"tilt": "0-25 degrees", "material": "textured polymer"}, 44.0),
        ("CLEAN-KEY-KIT", "Precision Electronics & Keyboard Cleaning Brush, Air Blower & Keycap Puller Kit", "Anti-static maintenance kit for switches, lenses, laptop fans, and USB-C ports.", {"type": "maintenance kit"}, 22.0),
        ("PORT-MON-15-OLED", "15.6-Inch 1080p Portable USB-C OLED Travel Monitor (400 nits)", "Ultra-thin second display powered by a single USB-C cable for mobile coding and field commissioning.", {"panel": "15.6-inch OLED", "interface": "2x USB-C + miniHDMI"}, 289.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(desk_more):
        brand = desk_brands[i % len(desk_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Workstation & Peripherals",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 6. Server, Storage & Rack Infrastructure (40 products)
    # =========================================================================
    rack_brands = ["EatonRack", "VertivCore", "SuperMicroSys", "KioxiaVault"]
    rack_items = [
        (
            "UPS-2U-3000VA-ONL",
            "EatonRack 2U 3000VA / 2700W Online Double-Conversion Rackmount UPS (Zero Transfer Time)",
            "EatonRack",
            "True online double-conversion rack UPS delivering continuous pure sine-wave power with 0ms switchover delay to protect critical database servers and network cores from blackouts and sags.",
            {"topology": "online double-conversion", "capacity": "3000VA / 2700W", "form": "2U rack", "transfer_time": "0 ms"},
            1280.0,
        ),
        (
            "UPS-1U-1500VA-ONL",
            "EatonRack 1U 1500VA / 1350W Online Double-Conversion Rackmount UPS",
            "EatonRack",
            "Space-saving 1U online double-conversion UPS with zero transfer time, SNMP network management card slot, and hot-swappable battery pack for edge server racks.",
            {"topology": "online double-conversion", "capacity": "1500VA / 1350W", "form": "1U rack", "transfer_time": "0 ms"},
            790.0,
        ),
        (
            "UPS-2U-1500VA-LI",
            "VertivCore 2U 1500VA Line-Interactive Rackmount UPS with AVR",
            "VertivCore",
            "Line-interactive rack UPS with automatic voltage regulation and 4ms transfer time suitable for non-critical office file servers and switches.",
            {"topology": "line-interactive", "capacity": "1500VA / 1000W", "form": "2U rack", "transfer_time": "4 ms"},
            445.0,
        ),
        (
            "PDU-1U-SW-8C13",
            "VertivCore 1U Horizontal Switched & Metered Rack PDU (8x IEC C13, SNMP/REST)",
            "VertivCore",
            "Network-managed 1U rack power distribution unit providing per-outlet remote reboot, real-time kWh/amp metering, and threshold SNMP alerts.",
            {"outlets": "8x C13", "management": "switched + outlet-metered", "form": "1U rack"},
            460.0,
        ),
        (
            "PDU-0U-MT-24C13",
            "VertivCore 0U Vertical Metered Rack PDU (20x C13 + 4x C19, 32A)",
            "VertivCore",
            "Zero-U vertical datacenter power strip monitoring phase load locally on OLED and remotely over HTTPS/SNMP without occupying rack U height.",
            {"outlets": "20x C13 + 4x C19", "management": "phase-metered", "form": "0U vertical"},
            385.0,
        ),
        (
            "SSD-U2-3840G-PLP",
            "KioxiaVault 3.84TB Enterprise PCIe Gen4 U.2 NVMe SSD with Power-Loss Protection",
            "KioxiaVault",
            "Hot-swap 2.5-inch U.2 datacenter NVMe drive featuring tantalum hardware power-loss protection (PLP) capacitors and 1 DWPD endurance for PostgreSQL and Ceph clusters.",
            {"capacity": "3.84 TB", "interface": "PCIe 4.0 U.2 NVMe", "plp": "hardware PLP", "endurance": "1 DWPD"},
            495.0,
        ),
        (
            "SSD-U2-7680G-PLP",
            "KioxiaVault 7.68TB Enterprise PCIe Gen4 U.2 NVMe SSD with Power-Loss Protection",
            "KioxiaVault",
            "High-capacity mixed-use enterprise U.2 NVMe storage with end-to-end data path protection and consistent low-tail-latency writes.",
            {"capacity": "7.68 TB", "interface": "PCIe 4.0 U.2 NVMe", "plp": "hardware PLP", "endurance": "1 DWPD"},
            890.0,
        ),
        (
            "SSD-M2-1920G-PLP",
            "KioxiaVault 1.92TB M.2 22110 Enterprise NVMe Boot & WAL SSD (Hardware PLP)",
            "KioxiaVault",
            "Extended-length 22110 enterprise M.2 NVMe drive with hardware power-loss protection designed for hypervisor boot mirrors and database write-ahead logs.",
            {"capacity": "1.92 TB", "interface": "M.2 22110 NVMe", "plp": "hardware PLP"},
            275.0,
        ),
        (
            "DAC-25G-SFP28-2M",
            "SuperMicroSys 2m Passive 25GBASE-CR Twinax SFP28 Direct-Attach Copper Cable",
            "SuperMicroSys",
            "Ultra-low-latency, sub-0.1W passive twinax SFP28 DAC cable linking top-of-rack 25GbE switches to server NICs.",
            {"speed": "25 Gbps", "connector": "SFP28 to SFP28", "length": "2m"},
            34.0,
        ),
        (
            "DAC-10G-SFPP-3M",
            "SuperMicroSys 3m Passive 10GBASE-CR Twinax SFP+ Direct-Attach Copper Cable",
            "SuperMicroSys",
            "Cost-effective passive 10GbE twinax copper jumper connecting SAN arrays and rack servers within adjacent cabinets.",
            {"speed": "10 Gbps", "connector": "SFP+ to SFP+", "length": "3m"},
            24.0,
        ),
        (
            "NIC-25G-DUAL-SFP28",
            "SuperMicroSys Dual-Port 25GbE SFP28 PCIe 4.0 Server Network Card (RDMA RoCEv2)",
            "SuperMicroSys",
            "Low-profile server Ethernet adapter with hardware RDMA RoCEv2 offload and SR-IOV virtualization for Kubernetes and distributed storage nodes.",
            {"ports": "2x 25G SFP28", "bus": "PCIe 4.0 x8", "offload": "RDMA RoCEv2 / SR-IOV"},
            265.0,
        ),
        (
            "KVM-IP-1P-PIKVM",
            "SuperMicroSys Open-Standard Hardware KVM-over-IP Remote BIOS & Virtual Media Box",
            "SuperMicroSys",
            "Out-of-band HDMI + USB-HID network KVM appliance enabling browser-based BIOS access, ISO mounting, and ATX hard power cycling for headless servers.",
            {"video": "1080p60 HDMI", "control": "USB HID + ATX power", "network": "1GbE + PoE"},
            235.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in rack_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Server & Rack Infra",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 28 more server/rack items -> 40 total
    rack_more = [
        ("UPS-EBM-2U-72V", "2U External Battery Module (EBM) for 3000VA Online Rack UPS", "Extends runtime of 2U 3000VA online double-conversion UPS during prolonged grid outages.", {"voltage": "72V DC", "form": "2U rack"}, 480.0),
        ("UPS-SNMP-CARD", "Gigabit SNMPv3 / HTTPS / Modbus Network Management Card for Rack UPS", "Enables automated graceful VM shutdown and Prometheus SNMP metrics export.", {"protocols": "SNMPv3 / HTTPS / SSH"}, 195.0),
        ("ATS-1U-16A-DUAL", "1U Dual-Input Automatic Transfer Switch (ATS, 2x C20 In, 8x C13 Out)", "Provides redundant A/B power feeds to single-PSU switches and firewalls with <10ms automatic failover.", {"rating": "16A 230V", "form": "1U rack"}, 390.0),
        ("PDU-1U-BASIC-12", "1U Horizontal Basic Aluminum Rack PDU (12x C13, 16A Breaker)", "Simple rugged horizontal distribution strip with hydraulic magnetic circuit breaker.", {"outlets": "12x C13", "form": "1U rack"}, 74.0),
        ("NIC-10G-DUAL-RJ45", "Dual-Port 10GBASE-T RJ45 PCIe 3.0 x8 Server Network Adapter", "Intel X550-class copper 10GbE server NIC backward compatible with 5G/2.5G/1G switches.", {"ports": "2x 10GBASE-T", "bus": "PCIe 3.0 x8"}, 179.0),
        ("HBA-SAS3-8I-IT", "8-Port 12Gb/s SAS/SATA PCIe Host Bus Adapter (IT-Mode Pass-Through)", "Non-RAID HBA controller ideal for ZFS, TrueNAS, and Ceph direct disk management.", {"ports": "2x SFF-8643 (8 drives)", "mode": "IT passthrough"}, 165.0),
        ("HDD-20TB-ENT-SATA", "20TB 7200RPM Helium Enterprise SATA 3.5-Inch Datacenter Hard Drive", "CMR rotational vibration-compensated 24x7 archival and NAS bulk storage drive.", {"capacity": "20 TB", "interface": "SATA 6Gbps CMR"}, 365.0),
        ("HDD-16TB-ENT-SAS", "16TB 7200RPM Dual-Port 12Gb/s Enterprise SAS 3.5-Inch Drive", "High-availability dual-path SAS bulk drive for redundant JBOD storage enclosures.", {"capacity": "16 TB", "interface": "SAS 12Gbps"}, 340.0),
        ("RAM-64G-DDR5-ECC", "64GB DDR5-5600 PC5-44800 Registered ECC RDIMM Server Memory", "Single-module server RDIMM correcting single-bit errors automatically for 24x7 stability.", {"capacity": "64 GB", "type": "DDR5-5600 RDIMM ECC"}, 245.0),
        ("RAM-32G-DDR4-ECC", "32GB DDR4-3200 PC4-25600 Registered ECC RDIMM Server Memory", "Reliable dual-rank ECC server memory module for existing Xeon and EPYC platforms.", {"capacity": "32 GB", "type": "DDR4-3200 RDIMM ECC"}, 88.0),
        ("CHASS-2U-8BAY", "2U 19-Inch 8-Bay Hot-Swap NVMe/SAS Rackmount Server Chassis (800W Redundant)", "Dual-PSU 2U server chassis supporting ATX/E-ATX motherboards and front-accessible drive caddies.", {"form": "2U", "bays": "8x 3.5/2.5 hot-swap"}, 540.0),
        ("CHASS-4U-GPU", "4U 19-Inch High-Airflow Quad-GPU AI Inference Server Chassis (2000W Redundant)", "Deep 4U rackmount chassis with 7 high-static-pressure fans engineered for multi-GPU inference cards.", {"form": "4U", "psu": "2000W 1+1 Platinum"}, 890.0),
        ("RAIL-UNIV-1U2U", "Tool-Less Ball-Bearing Sliding Rack Rail Kit (Adjustable 600-900mm Depth)", "Supports up to 45kg servers for effortless pull-out maintenance in 4-post cabinets.", {"load": "45 kg", "depth": "600-900mm"}, 68.0),
        ("SHELF-1U-CANT", "1U Vented Heavy-Duty Cantilever Fixed Rack Shelf (350mm Depth)", "Perforated cold-rolled steel shelf supporting mini-PCs, modems, and non-rackmount appliances.", {"form": "1U", "load": "25 kg"}, 36.0),
        ("BLANK-1U-SNAP-10", "1U Tool-Less Snap-In Rack Blanking Panels (Pack of 10)", "Blocks hot-aisle exhaust recirculation through empty rack slots to cut server intake temps.", {"form": "1U x 10", "mount": "tool-less snap"}, 42.0),
        ("CBL-MGMT-1U-BRUSH", "1U Horizontal Steel Brush-Strip Cable Pass-Through Panel", "Maintains front-to-back airflow sealing while routing patch cords cleanly into rack verticals.", {"form": "1U", "type": "brush strip"}, 24.0),
        ("PATCH-24P-CAT6A", "1U 24-Port Shielded Cat6A Modular Keystone Patch Panel with Ground Wire", "Rear support bar and snap-in shielded Cat6A jacks for clean structured rack cabling.", {"ports": "24x Cat6A shielded", "form": "1U"}, 76.0),
        ("CAGE-NUT-M6-100", "M6 Rackmount Cage Nuts, Screws & Nylon Washers Assortment (100-Pack)", "Black zinc-plated server cabinet hardware kit for square-hole 19-inch racks.", {"thread": "M6", "qty": "100 sets"}, 26.0),
        ("CBL-C14-C13-1M-5", "1m Heavy-Duty 14AWG IEC C14 to C13 Locking Server Power Cords (5-Pack)", "Color-coded locking rack power jumpers preventing accidental unplugging on A/B PDUs.", {"gauge": "14AWG", "length": "1m x 5"}, 39.0),
        ("RACK-WALL-12U", "12U Hinged 19-Inch Wall-Mount Network Cabinet (600mm Depth, Glass Door)", "Lockable vented wall cabinet housing switches, patch panels, and compact 1U UPS units.", {"height": "12U", "depth": "600mm"}, 295.0),
        ("RACK-OPEN-42U", "42U Adjustable-Depth 4-Post Open-Frame Server Rack (1000kg Capacity)", "Heavy-gauge numbered-U open server rack with leveling feet and heavy casters.", {"height": "42U", "load": "1000 kg"}, 520.0),
        ("ENV-MON-RACK", "1U Rack Environmental Sensor Hub (Temp, Humidity, Water Leak & Smoke, SNMP)", "Monitors front/rear cabinet temperatures and floor water leaks with Prometheus/SNMP traps.", {"sensors": "temp/RH/leak/door", "comms": "SNMP/HTTP"}, 260.0),
        ("QSFP-100G-DAC-2M", "2m 100GBASE-CR4 Passive QSFP28 Twinax Direct-Attach Cable", "High-bandwidth 100GbE inter-switch and GPU-cluster fabric jumper.", {"speed": "100 Gbps", "connector": "QSFP28"}, 72.0),
        ("QSFP-100G-SR4", "100GBASE-SR4 Multi-Mode MPO-12 Optical QSFP28 Transceiver (100m)", "Parallel optical transceiver linking spine-leaf datacenter switches over OM4 fiber.", {"speed": "100 Gbps", "fiber": "MMF MPO-12 100m"}, 118.0),
        ("PCI-RISER-X16-G4", "PCIe 4.0 x16 Shielded 2U Right-Angle Server Riser Card", "High-integrity signal riser enabling full-length NICs or accelerators inside 2U chassis.", {"bus": "PCIe 4.0 x16", "fit": "2U"}, 54.0),
        ("CONS-TRAY-1U-LCD", "1U 17-Inch Slide-Out Rackmount LCD Monitor, Keyboard & Touchpad Console", "Compact local crash-cart console built directly into 19-inch server racks.", {"form": "1U", "screen": "17-inch 1080p"}, 690.0),
        ("PSU-CRPS-1200W", "1200W 80+ Titanium Hot-Swap CRPS Redundant Server Power Supply Module", "High-efficiency spare hot-plug server power module matching standard CRPS cages.", {"power": "1200W", "efficiency": "80+ Titanium"}, 245.0),
        ("THERM-PASTE-SRV", "High-Conductivity Non-Curing Phase-Change Server CPU Thermal Pad (40x40mm)", "Eliminates pump-out degradation on high-TDP Xeon and EPYC datacenter processors.", {"conductivity": "8.5 W/mK", "size": "40x40mm"}, 18.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(rack_more):
        brand = rack_brands[i % len(rack_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Server & Rack Infra",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 7. Test, Measurement & Lab Instruments (40 products)
    # =========================================================================
    lab_brands = ["FlukeBench", "RigolWave", "SeekTherm", "HakkoLab"]
    lab_items = [
        (
            "OSC-4CH-200M-LAB",
            "RigolWave 4-Channel 200MHz 2GSa/s Digital Storage Oscilloscope (12-Bit)",
            "RigolWave",
            "High-resolution 12-bit 4-channel 200MHz benchtop digital oscilloscope with 100Mpts memory depth, SPI/I2C/UART/CAN protocol decoding, and LAN SCPI automation.",
            {"channels": "4", "bandwidth": "200 MHz", "adc": "12-bit", "sample_rate": "2 GSa/s"},
            695.0,
        ),
        (
            "OSC-2CH-100M-LAB",
            "RigolWave 2-Channel 100MHz 1GSa/s Compact Digital Oscilloscope",
            "RigolWave",
            "Entry-level dual-channel 100MHz benchtop oscilloscope for power-supply ripple inspection and general MCU debugging.",
            {"channels": "2", "bandwidth": "100 MHz", "adc": "8-bit", "sample_rate": "1 GSa/s"},
            345.0,
        ),
        (
            "OSC-4CH-500M-PRO",
            "RigolWave 4-Channel 500MHz 4GSa/s Mixed-Signal Oscilloscope (16 Logic Ch)",
            "RigolWave",
            "High-bandwidth 500MHz mixed-signal oscilloscope combining 4 analog inputs and 16 digital logic channels for high-speed DDR and Ethernet PHY analysis.",
            {"channels": "4 analog + 16 digital", "bandwidth": "500 MHz", "sample_rate": "4 GSa/s"},
            1890.0,
        ),
        (
            "THERM-CAM-256-PRO",
            "SeekTherm 256x192 IR Handheld Thermal Imaging Camera (-20C to 550C, Wi-Fi)",
            "SeekTherm",
            "Radiometric infrared heat camera pinpointing overloaded circuit breakers, hot electrical busbars, failing motor bearings, and shorted PCB components immediately.",
            {"resolution": "256x192 IR", "range": "-20C to +550C", "netd": "<40 mK"},
            429.0,
        ),
        (
            "THERM-CAM-384-IND",
            "SeekTherm 384x288 High-Resolution Industrial Thermal Imager with Macro Lens",
            "SeekTherm",
            "Precision infrared thermography camera with macro attachment spotting tiny 0402 SMD hotspots on circuit boards and high-voltage switchgear faults.",
            {"resolution": "384x288 IR", "range": "-20C to +650C", "netd": "<35 mK"},
            980.0,
        ),
        (
            "CLAMP-TRMS-600A",
            "FlukeBench True-RMS AC/DC 600A Digital Clamp Meter with Inrush Current (CAT IV)",
            "FlukeBench",
            "Safety-rated CAT IV 600V clamp ammeter measuring non-linear VFD motor currents, DC battery draw, and startup inrush peaks without breaking live conductors.",
            {"current": "600A AC/DC", "safety": "CAT IV 600V", "feature": "True-RMS + Inrush"},
            265.0,
        ),
        (
            "DMM-TRMS-BENCH",
            "FlukeBench 6.5-Digit Precision Benchtop Digital Multimeter (USB/LAN SCPI)",
            "FlukeBench",
            "Laboratory-grade 6.5-digit True-RMS multimeter delivering 0.0035% DCV accuracy and automated Python SCPI data logging for hardware validation benches.",
            {"digits": "6.5-digit", "comms": "USB / LAN SCPI", "type": "benchtop DMM"},
            680.0,
        ),
        (
            "DMM-HAND-IP67",
            "FlukeBench Rugged IP67 Waterproof Industrial True-RMS Handheld Multimeter",
            "FlukeBench",
            "Drop-tested field electrician multimeter with low-pass VFD filter, temperature thermocouple input, and CAT IV 600V protection.",
            {"counts": "6000 count", "safety": "CAT IV 600V", "ingress": "IP67"},
            295.0,
        ),
        (
            "BPSU-3CH-30V5A",
            "RigolWave Programmable 3-Channel Linear Bench DC Power Supply (2x 30V/5A + 6V/3A)",
            "RigolWave",
            "Ultra-low-ripple (<350uVrms) linear programmable laboratory DC power supply with per-channel OCP/OVP protection and LAN/USB automation.",
            {"channels": "3 isolated", "output": "2x 30V/5A + 6V/3A", "type": "linear low-noise"},
            449.0,
        ),
        (
            "SOLDER-ESD-120W",
            "HakkoLab 120W ESD-Safe Rapid-Heat Digital Soldering Station (C245 Cartridge)",
            "HakkoLab",
            "2-second heat-up precision soldering iron with auto-sleep cradle and grounded ESD tip for lead-free multilayer PCB rework.",
            {"power": "120W", "tips": "C245 cartridge", "safety": "ESD-safe"},
            245.0,
        ),
        (
            "NET-QUAL-10G",
            "FlukeBench 10GbE Copper & Fiber Network Cable Qualifier and PoE++ Load Tester",
            "FlukeBench",
            "Handheld field tester verifying Cat6A 10Gbps link qualification, TDR cable fault distance, VLAN/LLDP switch port discovery, and 90W PoE++ under real load.",
            {"tests": "10G Cat6A / TDR / 90W PoE++ / LLDP"},
            1490.0,
        ),
        (
            "LOGIC-16CH-500M",
            "RigolWave 16-Channel 500MS/s USB-C Logic Analyzer & Protocol Decoder",
            "RigolWave",
            "Pocket aluminum logic analyzer capturing deep multi-second SPI, I2C, CAN-FD, and I2S digital streams directly into cross-platform desktop software.",
            {"channels": "16 digital + analog", "sample_rate": "500 MS/s"},
            385.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in lab_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Test & Lab Instruments",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 28 more test/lab instruments -> 40 total
    lab_more = [
        ("ELOA-DC-300W", "300W Programmable DC Electronic Load (150V/30A, Battery & PSU Testing)", "Tests switching power supplies, solar regulators, and battery packs under CC/CV/CR/CP dynamic profiles.", {"power": "300W", "rating": "150V 30A"}, 365.0),
        ("LCR-HAND-100KHZ", "100kHz Precision Handheld LCR Meter (ESR, Capacitance, Inductance)", "Diagnoses dried-out switching PSU electrolytic capacitors and matches SMD inductors with Kelvin clips.", {"frequency": "100Hz-100kHz", "accuracy": "0.2%"}, 215.0),
        ("AWG-2CH-60MHZ", "Dual-Channel 60MHz Arbitrary Waveform & Function Generator", "Generates precision sine, pulse, sweep, and custom sensor-emulation waveforms for bench testing.", {"channels": "2", "bandwidth": "60 MHz"}, 375.0),
        ("SPEC-VNA-6GHZ", "50kHz-6GHz Portable Vector Network Analyzer (NanoVNA Pro Class)", "Measures antenna SWR, coaxial cable loss, and RF filter S-parameters for Wi-Fi, 5G, and LoRa tuning.", {"frequency": "50kHz-6GHz", "type": "VNA"}, 249.0),
        ("INSUL-MEGG-1KV", "1000V Digital Insulation Resistance Tester (Megohmmeter, CAT IV)", "Verifies motor windings, feeder cables, and transformer dielectric insulation safely.", {"voltage": "50V-1000V DC", "safety": "CAT IV 600V"}, 380.0),
        ("LOOP-CAL-420MA", "Precision 4-20mA Process Loop Calibrator & Source Meter", "Sources, simulates, and measures 4-20mA PLC instrumentation loops with 24V loop power built in.", {"range": "0-24mA", "accuracy": "0.02%"}, 325.0),
        ("PROBE-DIFF-100M", "100MHz 1500V High-Voltage Differential Oscilloscope Probe", "Allows safe non-grounded oscilloscope measurements across mains inverters and 3-phase motor drives.", {"bandwidth": "100 MHz", "voltage": "1500V"}, 295.0),
        ("PROBE-CURR-100A", "100A DC/AC Hall-Effect Clamp Oscilloscope Current Probe (100kHz)", "Visualizes switching regulator and motor phase current waveforms directly on bench scopes.", {"current": "100A AC/DC", "bandwidth": "100 kHz"}, 310.0),
        ("HOTAIR-REWORK-1KW", "1000W Digital Hot-Air SMD Rework Station with Brushless Vortex Fan", "Precision temperature-controlled air gun for QFN, BGA, and USB-C connector desoldering.", {"power": "1000W", "airflow": "120 L/min"}, 195.0),
        ("MICRO-TRINO-45X", "7x-45x Trinocular Stereo Inspection Microscope with 4K HDMI Camera & Ring Light", "Long-working-distance PCB soldering microscope for fine-pitch IC rework and failure forensics.", {"zoom": "7x-45x", "camera": "4K HDMI/USB"}, 465.0),
        ("FUME-EXT-HEPA", "Benchtop HEPA + Activated Carbon Soldering Fume Extractor (240 m3/h)", "Whisper-quiet 3-stage filtration removing rosin flux smoke and VOCs from lab workbenches.", {"filters": "Pre + HEPA13 + Carbon"}, 179.0),
        ("ESD-MAT-12060", "1200x600mm Dual-Layer Dissipative Rubber ESD Bench Mat with Ground Cord", "Heat-resistant anti-static work surface protecting sensitive CMOS and FPGA boards from static discharge.", {"size": "1200x600mm", "resistance": "10^6-10^9 Ohm"}, 54.0),
        ("USBC-PD-ANALYZ", "USB-C PD 3.1 / PPS Inline Protocol & Voltage/Current Power Meter", "Captures USB-C power-delivery negotiation packets, ripple, and real-time wattage up to 240W.", {"rating": "48V 5A 240W", "protocol": "PD 3.1 + PPS"}, 68.0),
        ("OPT-PWR-MTR-VFL", "Fiber Optic Optical Power Meter + 10mW Visual Fault Locator Kit", "Measures dBm attenuation on single-mode and multi-mode SFP links and traces broken fiber bends.", {"wavelengths": "850-1625nm", "vfl": "10mW red laser"}, 84.0),
        ("TONE-PROBE-ETH", "Digital Anti-Interference Network Cable Toner & Live PoE Wiremapper", "Traces unlabeled Cat6/Cat6A runs inside dense patch panels without tripping live switch ports.", {"type": "digital toner + wiremap"}, 124.0),
        ("TACH-LASER-RPM", "Non-Contact Optical Laser Tachometer (2.5-99,999 RPM)", "Measures motor shaft, fan, and spindle rotational speed safely from up to 50cm away.", {"range": "2.5-99999 RPM", "type": "laser optical"}, 48.0),
        ("SPL-MTR-CLASS2", "Class-2 Digital Sound Level Decibel Meter (30-130 dBA, Data Logger)", "Verifies datacenter rack acoustics, machinery noise compliance, and fan dBA ratings.", {"accuracy": "Class 2", "range": "30-130 dBA"}, 92.0),
        ("BORESC-DUAL-5M", "5m Articulating Dual-Lens IP67 Industrial Inspection Endoscope Camera", "Inspects conduit blockages, HVAC ducts, and inside machinery housings on a 5-inch IPS screen.", {"length": "5m", "probe": "IP67 dual lens"}, 149.0),
        ("TORQ-ELEC-30NM", "1.5-30 Nm Precision Digital Torque Screwdriver & Ratchet Set", "Ensures repeatable busbar, breaker lug, and heatsink clamping force with audible/LED alerts.", {"range": "1.5-30 Nm", "accuracy": "+/-2%"}, 165.0),
        ("CRIMP-FERRULE-KIT", "Self-Adjusting Hex Bootlace Ferrule Crimper with 1200 Wire Ferrules", "Produces gas-tight DIN-rail terminal terminations from 24 AWG to 7 AWG.", {"range": "0.25-10 mm2", "type": "hex ratchet"}, 44.0),
        ("CRIMP-RJ45-PASS", "Pass-Through Cat6A Shielded RJ45 Modular Crimp Tool & Stripper", "Cleanly terminates shielded industrial Ethernet plugs with flush wire trim.", {"fit": "Cat5e/Cat6/Cat6A"}, 52.0),
        ("SOLDER-PASTE-DISP", "Precision ESD Ultrasonic PCB Flux Cleaner & 63/37 Solder Wire Lab Kit", "Essential bench consumables for clean prototype hand-assembly and rework.", {"type": "rework consumables"}, 39.0),
        ("ULTRAS-CLN-3L", "3-Liter Digital Heated Ultrasonic PCB & Parts Cleaner (40kHz)", "Removes ionic flux residue and grime from circuit boards and mechanical valves.", {"capacity": "3L", "frequency": "40 kHz"}, 118.0),
        ("CALIPER-DIG-150", "150mm IP67 Coolant-Proof Stainless Digital Vernier Caliper (0.01mm)", "Precision mechanical measurement tool for enclosure cutouts, PCB standoffs, and shafts.", {"range": "0-150mm", "resolution": "0.01mm"}, 89.0),
        ("IR-THERM-LASER", "Dual-Laser 12:1 Non-Contact Infrared Spot Thermometer (-50..800C)", "Quick handheld surface temperature check for bearings, radiators, and exhaust manifolds.", {"range": "-50C to 800C", "ratio": "12:1"}, 56.0),
        ("PWR-QUAL-3PH", "3-Phase Handheld Power Quality & Harmonics Analyzer with Rogowski Coils", "Diagnoses voltage sags, THD harmonics, and neutral overloads across industrial panels.", {"phases": "3-phase + N", "sensors": "4x 3000A Rogowski"}, 1850.0),
        ("PREHEAT-PCB-100", "100x100mm USB-C/AC Mini Ceramic SMD PCB Hot-Plate Preheater", "Preheats aluminum LED boards and dense ground planes for effortless component reflow.", {"plate": "100x100mm", "max_temp": "350C"}, 94.0),
        ("LABEL-IND-THERM", "Industrial Thermal-Transfer Wire Wrap & Heat-Shrink Cable Label Printer", "Prints durable oil- and UV-resistant panel tags, breaker schedules, and patch-cord wraps.", {"media": "heat-shrink + vinyl wrap"}, 169.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(lab_more):
        brand = lab_brands[i % len(lab_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Test & Lab Instruments",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # =========================================================================
    # 8. Smart Building, Access Control & Security (40 products)
    # =========================================================================
    sec_brands = ["AxisGuard", "HidVault", "AqaraSense", "MilesightIoT"]
    sec_items = [
        (
            "CAM-4K-TUR-IR30",
            "AxisGuard 4K 8MP Outdoor PoE IP Turret Camera with 30m IR Night Vision (IP67/IK10)",
            "AxisGuard",
            "Vandal-resistant 4K PoE turret security camera featuring 120dB WDR, 30-meter infrared night vision, on-edge person/vehicle AI detection, and ONVIF Profile S/T.",
            {"resolution": "4K 8MP", "night_vision": "30m IR", "power": "PoE 802.3af", "rating": "IP67 / IK10"},
            219.0,
        ),
        (
            "CAM-4K-BUL-IR50",
            "AxisGuard 4K 8MP Motorized Varifocal Outdoor PoE Bullet Camera (50m IR, IP67)",
            "AxisGuard",
            "Long-range motorized zoom bullet camera capturing license plates and perimeter driveways at up to 50m in complete darkness.",
            {"resolution": "4K 8MP", "night_vision": "50m IR", "lens": "2.8-12mm motorized", "rating": "IP67"},
            295.0,
        ),
        (
            "CAM-5MP-FISH-360",
            "AxisGuard 5MP 360-Degree Indoor Ceiling Fisheye PoE Camera (ONVIF)",
            "AxisGuard",
            "Single-lens panoramic warehouse and lobby security camera providing dewarped quad-view coverage with zero blind spots.",
            {"resolution": "5MP 360-deg", "power": "PoE", "mount": "ceiling"},
            265.0,
        ),
        (
            "RFID-WIEG-NFC-IP65",
            "HidVault Mullion RFID 13.56MHz DESFire & NFC Office Door Access Badge Reader (Wiegand/OSDP)",
            "HidVault",
            "Encrypted smart-card and mobile NFC employee badge reader supporting Wiegand 26/34-bit and RS-485 OSDP v2 secure channels for office door entry control.",
            {"freq": "13.56MHz MIFARE DESFire + NFC", "interface": "OSDP / Wiegand", "rating": "IP65"},
            174.0,
        ),
        (
            "RFID-KPAD-PIN-IP66",
            "HidVault Outdoor Backlit PIN Keypad + RFID Smart Card Door Access Reader",
            "HidVault",
            "Dual-factor badge plus PIN entry terminal for server rooms and exterior warehouse doors.",
            {"auth": "RFID + PIN", "interface": "OSDP / Wiegand", "rating": "IP66"},
            215.0,
        ),
        (
            "MAG-LOCK-1200LB",
            "HidVault 1200 lb Holding Force Fail-Safe Electromagnetic Door Lock (12/24V DC)",
            "HidVault",
            "Heavy-duty 1200 lb (540 kg) fail-safe maglock with built-in Hall-effect lock status sensor and instant fire-alarm power-cut release for perimeter commercial doors.",
            {"holding_force": "1200 lb (540 kg)", "mode": "fail-safe", "voltage": "12/24V DC"},
            139.0,
        ),
        (
            "MAG-LOCK-600LB",
            "HidVault 600 lb Holding Force Fail-Safe Electromagnetic Door Lock (12/24V DC)",
            "HidVault",
            "Standard 600 lb fail-safe magnetic lock for interior office doors, glass frames, and server closets.",
            {"holding_force": "600 lb (270 kg)", "mode": "fail-safe", "voltage": "12/24V DC"},
            84.0,
        ),
        (
            "STRIKE-FS-24V",
            "HidVault Heavy-Duty Fail-Secure Electric Door Strike (Stainless, 12/24V)",
            "HidVault",
            "Mortise electric latch strike remaining locked during power outages while allowing mechanical free egress from inside.",
            {"mode": "fail-secure", "voltage": "12/24V DC", "material": "stainless steel"},
            112.0,
        ),
        (
            "CO2-NDIR-ZIG-MAT",
            "AqaraSense NDIR CO2, Temperature & Humidity Air Quality Monitor (Matter / Zigbee)",
            "AqaraSense",
            "True dual-beam NDIR carbon dioxide indoor air monitor alerting conference rooms and classrooms when CO2 rises above 1000 ppm to automate fresh-air ventilation.",
            {"sensor": "NDIR CO2 + Temp + RH", "protocol": "Matter / Zigbee / Thread"},
            98.0,
        ),
        (
            "CO2-LORA-EINK",
            "MilesightIoT LoRaWAN E-Ink Smart Office CO2, TVOC & Barometric Monitor (3-Year Battery)",
            "MilesightIoT",
            "Wire-free long-range LoRaWAN environmental quality node with ultra-low-power e-paper display for multi-floor commercial buildings.",
            {"sensor": "NDIR CO2 + TVOC + Temp + RH", "protocol": "LoRaWAN", "battery": "3 years"},
            165.0,
        ),
        (
            "LEAK-LORA-SPOT",
            "MilesightIoT LoRaWAN IP67 Water Leak & Flood Rope Sensor (5-Year Battery)",
            "MilesightIoT",
            "Battery-powered wireless water-intrusion detector placed under raised datacenter floors, HVAC drip pans, and mechanical rooms to trigger instant leak alerts.",
            {"detection": "water leak rope 3m", "protocol": "LoRaWAN", "rating": "IP67"},
            89.0,
        ),
        (
            "CTRL-DOOR-4P-POE",
            "HidVault 4-Door PoE+ Network Access Control Panel (OSDP / Wiegand, REST API)",
            "HidVault",
            "DIN-rail / wall-cabinet IP door controller managing 4 badge readers, 4 locks, REX buttons, and fire-alarm relays with offline local credential caching.",
            {"doors": "4 doors", "power": "PoE++ or 12/24V", "api": "REST / OSDP"},
            485.0,
        ),
    ]
    for sku, title, brand, desc, specs, price in sec_items:
        items.append(
            {
                "sku": sku,
                "title": title,
                "brand": brand,
                "category": "Smart Building & Security",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    # 28 more smart building/security products -> 40 total
    sec_more = [
        ("NVR-16CH-POE-4K", "16-Channel 4K ONVIF Network Video Recorder (2x SATA, 16x PoE+)", "Dedicated Linux NVR appliance recording up to sixteen 4K IP security cameras with smart timeline search.", {"channels": "16x PoE+", "bays": "2x 3.5-inch SATA"}, 440.0),
        ("INTERCOM-SIP-POE", "IP65 Stainless PoE Video Door Intercom with SIP VoIP & RFID Reader", "Weatherproof entry station calling office IP phones or mobile apps with one-tap gate unlock.", {"protocol": "SIP / ONVIF / RFID", "rating": "IP65"}, 365.0),
        ("REX-TOUCH-IR", "No-Touch Infrared Request-to-Exit (REX) Door Release Button (Stainless)", "Hygienic contactless wave-to-exit sensor releasing magnetic locks cleanly from inside secure rooms.", {"type": "IR contactless REX", "voltage": "12/24V DC"}, 38.0),
        ("BG-EMERG-GRN", "Resettable Green Emergency Door Release Break-Glass Call Point (DPDT)", "Mandatory code-compliant manual fail-safe override cutting power directly to magnetic door locks.", {"contacts": "DPDT", "reset": "key resettable"}, 26.0),
        ("BRKT-ZL-1200", "Anodized Aluminum Z & L Mounting Bracket Kit for 1200 lb Maglock", "Inswinging door bracket assembly cleanly aligning 1200 lb electromagnetic locks on hollow-metal frames.", {"fit": "1200 lb maglock", "material": "aluminum"}, 42.0),
        ("BRKT-ZL-600", "Anodized Aluminum Z & L Mounting Bracket Kit for 600 lb Maglock", "Mounting bracket set for interior inward-opening office doors using 600 lb maglocks.", {"fit": "600 lb maglock", "material": "aluminum"}, 32.0),
        ("CARD-DESF-100", "MIFARE DESFire EV3 4K Blank Printable PVC Access Badges (Pack of 100)", "AES-128 encrypted contactless employee ID cards preventing badge cloning.", {"chip": "DESFire EV3 4K", "qty": "100"}, 145.0),
        ("DOOR-CONT-REC", "Recessed Steel-Door Magnetic Contact Reed Switch (NC, 10-Pack)", "Concealed frame sensor verifying whether server room and perimeter doors are fully closed.", {"type": "recessed reed NC", "qty": "10"}, 34.0),
        ("PRES-MMW-ZIG", "24GHz mmWave Human Presence & Micro-Motion Ceiling Sensor (Zigbee / PoE)", "Detects stationary seated occupants in meeting rooms so lights and HVAC never turn off mid-meeting.", {"radar": "24GHz mmWave", "protocol": "Zigbee"}, 64.0),
        ("PIR-PET-DUAL", "Dual-Tech PIR + Microwave Intrusion Motion Detector (Anti-Masking)", "Eliminates false alarms from drafts and heaters in warehouse corridors.", {"tech": "PIR + microwave", "grade": "EN50131 Grade 3"}, 72.0),
        ("OCC-COUNT-3D", "Overhead 3D Time-of-Flight Privacy-Safe People Counter (PoE / MQTT)", "Counts anonymous lobby and retail footfall at 99% accuracy without capturing identifiable video.", {"sensor": "3D ToF anonymous", "comms": "PoE + MQTT"}, 490.0),
        ("LEAK-ZIG-PUCK", "Compact Wireless Water Leak & Drip Detector Puck (Zigbee / Matter)", "Slides beneath sinks, water heaters, and coffee machines with 2-year coin-cell battery.", {"protocol": "Zigbee / Matter", "rating": "IP67"}, 28.0),
        ("VALVE-SHUT-ZIG", "Motorized Smart Water Main Shutoff Valve Actuator (DN20/DN25, Zigbee)", "Clamps onto existing ball valves to automatically shut off water supply when a leak sensor triggers.", {"fit": "DN20/DN25 ball valve", "protocol": "Zigbee"}, 96.0),
        ("TEMP-LORA-COLD", "LoRaWAN Cold-Chain Freezer Temperature Probe (-40C to +85C, External PT100)", "Wireless pharmacy and food cold-storage logger transmitting automated HACCP compliance records.", {"range": "-40C to +85C", "protocol": "LoRaWAN"}, 129.0),
        ("PLUG-MT-ZIG-16A", "16A Smart Energy-Monitoring Zigbee Power Plug (Repeater + kWh)", "Measures real-time appliance power draw and extends Zigbee mesh coverage across offices.", {"rating": "16A", "protocol": "Zigbee 3.0"}, 29.0),
        ("RELAY-DIN-ZIG-2C", "Dual-Channel 16A DIN Rail Smart Lighting & HVAC Relay (Zigbee / Matter)", "Retrofits electrical distribution boards with automated schedule and occupancy lighting control.", {"channels": "2x 16A", "mount": "DIN rail"}, 54.0),
        ("HUB-ZIG-POE", "Ethernet PoE Zigbee 3.0 & Thread Border Router Coordinator (CC2652P)", "Dedicated network-attached coordinator positioning smart-building radio coverage centrally via PoE.", {"radios": "Zigbee 3.0 + Thread", "power": "PoE"}, 68.0),
        ("SMOKE-PHOTO-ZIG", "EN14604 Photoelectric Smart Smoke & Heat Alarm (10-Year Battery, Zigbee)", "Interlinked optical fire detector pushing instant mobile and BMS alerts.", {"battery": "10-year sealed", "protocol": "Zigbee"}, 49.0),
        ("SIREN-STRB-OUT", "Outdoor IP65 115dB Piezo Alarm Siren & Red Strobe Beacon (12/24V)", "Tamper-protected weatherproof audible/visual deterrent for commercial perimeters.", {"volume": "115 dB", "rating": "IP65"}, 58.0),
        ("PM25-MODB-WALL", "Wall-Mount PM2.5 / PM10 Particulate & VOC Air Quality Transmitter (RS-485/BACnet)", "Laser-scattering dust and air-quality sensor tying directly into commercial BACnet HVAC controllers.", {"sensors": "PM2.5/PM10/VOC", "comms": "Modbus / BACnet"}, 185.0),
        ("THERM-BAC-HVAC", "Smart Commercial Fan-Coil HVAC Thermostat (BACnet MS/TP & Modbus)", "Glass touchscreen room controller managing 2-pipe/4-pipe valves and EC fan speeds.", {"comms": "BACnet / Modbus", "voltage": "24V AC"}, 164.0),
        ("CAM-ANPR-LPR", "Dedicated 4MP License Plate Recognition (ANPR/LPR) Gate Camera (PoE, Relay Out)", "High-shutter IR camera reading vehicle plates at up to 70 km/h and opening parking barriers automatically.", {"feature": "on-edge ANPR/LPR", "relay": "barrier trigger"}, 520.0),
        ("CAM-THERM-PERIM", "Dual-Spectrum Thermal + Optical Perimeter Intrusion Camera (PoE, IP67)", "Detects human trespassers across 150m fence lines through fog, foliage, and pitch darkness.", {"spectrum": "thermal + 4MP optical", "rating": "IP67"}, 1190.0),
        ("JBOX-CAM-ALU", "IP66 Die-Cast Aluminum Waterproof Conduit Junction Box for Turret Cameras", "Conceals RJ45 PoE pigtails cleanly behind wall- and soffit-mounted security cameras.", {"material": "aluminum", "rating": "IP66"}, 24.0),
        ("PSU-ACC-12V5A-BB", "12V 5A Access Control Power Supply Box with 7Ah Battery Charger & Fire Relay", "Metal lockable access-control charger cabinet sustaining door controllers and maglocks during power loss.", {"output": "12V 5A", "feature": "battery backup + fire relay"}, 118.0),
        ("KEYBOX-SMART-PIN", "Wall-Mount Steel Audit-Trail Smart Key Safe (BLE + Time-Limited PIN)", "Issues expiring contractor access codes and logs every physical key retrieval.", {"material": "hardened steel", "auth": "time-limited PIN / BLE"}, 135.0),
        ("SOLAR-CAM-KIT", "Off-Grid 40W Solar Panel & 20Ah LiFePO4 PoE Power Kit for Remote Cameras", "Autonomous solar power pole box driving a 4G router and PoE security camera with 4-day cloudy autonomy.", {"panel": "40W", "battery": "20Ah LiFePO4"}, 345.0),
        ("BATT-12V-9AH-AGM", "12V 9Ah Sealed Lead-Acid AGM Standby Battery for Alarm & Access Panels", "Maintenance-free VRLA replacement backup battery with F2 spade terminals.", {"voltage": "12V", "capacity": "9Ah AGM"}, 29.0),
    ]
    for i, (sku, title, desc, specs, price) in enumerate(sec_more):
        brand = sec_brands[i % len(sec_brands)]
        items.append(
            {
                "sku": sku,
                "title": f"{brand} {title}",
                "brand": brand,
                "category": "Smart Building & Security",
                "description": desc,
                "specs": specs,
                "price_usd": price,
            }
        )

    products: list[Product] = []
    for idx, raw in enumerate(items, start=1):
        products.append(
            Product(
                product_id=f"PRD-{idx:04d}",
                sku=raw["sku"],
                title=raw["title"],
                brand=raw["brand"],
                category=raw["category"],
                description=raw["description"],
                specs=raw["specs"],
                price_usd=raw["price_usd"],
            )
        )
    return products


def _make_qrels() -> list[QrelQuery]:
    """Generate 60 graded relevance queries evenly split across 4 IR regimes (15 each)."""
    raw_queries: list[tuple[str, str, str, dict[str, int]]] = [
        # --- 1. exact_sku_code (15 queries) ---
        ("Q01", "DRP-24V240W-S1", "exact_sku_code", {"DRP-24V240W-S1": 2, "DRP-24V240W-RED": 1}),
        ("Q02", "DRP-48V480W-S3", "exact_sku_code", {"DRP-48V480W-S3": 2, "DRP-24V480W-S3": 1}),
        ("Q03", "replacement for ISW-8POE-2SFP", "exact_sku_code", {"ISW-8POE-2SFP": 2, "ISW-8POE-IP67": 1}),
        ("Q04", "CAT6A-SFTP-305M-BLK", "exact_sku_code", {"CAT6A-SFTP-305M-BLK": 2}),
        ("Q05", "PROX-M12-NPN-8MM", "exact_sku_code", {"PROX-M12-NPN-8MM": 2, "PROX-M12-PNP-4MM": 1}),
        ("Q06", "USLV-420MA-4M", "exact_sku_code", {"USLV-420MA-4M": 2, "USLV-RS485-8M": 1}),
        ("Q07", "NEMA4X-403020-SS", "exact_sku_code", {"NEMA4X-403020-SS": 2, "NEMA4X-604025-SS": 1}),
        ("Q08", "HTR-DIN-150W-PTC", "exact_sku_code", {"HTR-DIN-150W-PTC": 2, "HTR-DIN-50W-PTC": 1}),
        ("Q09", "TB4-DOCK-96W-DUAL", "exact_sku_code", {"TB4-DOCK-96W-DUAL": 2}),
        ("Q10", "GAN-140W-USBC-4P", "exact_sku_code", {"GAN-140W-USBC-4P": 2, "GAN-240W-DESK-6P": 1}),
        ("Q11", "UPS-2U-3000VA-ONL", "exact_sku_code", {"UPS-2U-3000VA-ONL": 2, "UPS-1U-1500VA-ONL": 1}),
        ("Q12", "SSD-U2-3840G-PLP", "exact_sku_code", {"SSD-U2-3840G-PLP": 2, "SSD-U2-7680G-PLP": 1}),
        ("Q13", "OSC-4CH-200M-LAB", "exact_sku_code", {"OSC-4CH-200M-LAB": 2, "OSC-4CH-500M-PRO": 1}),
        ("Q14", "CAM-4K-TUR-IR30", "exact_sku_code", {"CAM-4K-TUR-IR30": 2, "CAM-4K-BUL-IR50": 1}),
        ("Q15", "RFID-WIEG-NFC-IP65", "exact_sku_code", {"RFID-WIEG-NFC-IP65": 2, "RFID-KPAD-PIN-IP66": 1}),

        # --- 2. semantic_intent (15 queries: problem-driven, low lexical overlap) ---
        (
            "Q16",
            "prevent moisture buildup and winter frost inside outdoor electrical control cabinet",
            "semantic_intent",
            {"HTR-DIN-150W-PTC": 2, "HTR-DIN-400W-FAN": 2, "HYGRO-DIN-24V": 2, "HTR-DIN-50W-PTC": 1, "DESICC-DIN-500G": 1},
        ),
        (
            "Q17",
            "share one ultrawide display keyboard and mouse between two laptops on a desk",
            "semantic_intent",
            {"KVM-2PC-4K120-USBC": 2, "KVM-4PC-4K60-DP": 1},
        ),
        (
            "Q18",
            "detect steel parts moving down an assembly belt without touching them",
            "semantic_intent",
            {"PROX-M12-PNP-4MM": 2, "PROX-M18-PNP-12MM": 2, "PROX-M12-NPN-8MM": 1, "PROX-M30-PNP-22MM": 1},
        ),
        (
            "Q19",
            "connect old serial factory equipment to a modern Ethernet TCP network",
            "semantic_intent",
            {"GW-MB-RS485-1P": 2, "GW-MB-RS485-4P": 2, "GW-OPCUA-EDGE": 1},
        ),
        (
            "Q20",
            "keep database servers running with zero interruption when building power fails",
            "semantic_intent",
            {"UPS-2U-3000VA-ONL": 2, "UPS-1U-1500VA-ONL": 2, "ATS-1U-16A-DUAL": 1},
        ),
        (
            "Q21",
            "avoid losing written database pages on NVMe storage during sudden power cuts",
            "semantic_intent",
            {"SSD-U2-3840G-PLP": 2, "SSD-U2-7680G-PLP": 2, "SSD-M2-1920G-PLP": 2},
        ),
        (
            "Q22",
            "stop a robot arm immediately if a worker puts their hand into the cell",
            "semantic_intent",
            {"CURT-SAFE-900MM": 2, "REL-SAFE-ESTOP": 1},
        ),
        (
            "Q23",
            "access BIOS and reinstall operating system remotely on a frozen headless server",
            "semantic_intent",
            {"KVM-IP-1P-PIKVM": 2, "CONS-ETH-4P": 1},
        ),
        (
            "Q24",
            "reduce wrist pain and forearm twisting during long coding hours",
            "semantic_intent",
            {"MS-VERT-ERGO-WL": 2, "KB-SPLIT-ERGO-QMK": 2, "MS-TRACK-THUMB-WL": 1},
        ),
        (
            "Q25",
            "get instant alerts if cooling pipes drip water under raised server room floor",
            "semantic_intent",
            {"LEAK-LORA-SPOT": 2, "ENV-MON-RACK": 2, "LEAK-ZIG-PUCK": 1},
        ),
        (
            "Q26",
            "keep meeting room lights from turning off while people sit quietly at the table",
            "semantic_intent",
            {"PRES-MMW-ZIG": 2},
        ),
        (
            "Q27",
            "isolate noisy electrical ground loops ruining analog sensor signals to PLC",
            "semantic_intent",
            {"LOOP-ISO-420": 2, "TEMP-KTYPE-DIN": 1},
        ),
        (
            "Q28",
            "remotely reboot a hung network switch port by port over SNMP",
            "semantic_intent",
            {"PDU-1U-SW-8C13": 2},
        ),
        (
            "Q29",
            "cool a sealed outdoor electronics box without letting factory dust inside",
            "semantic_intent",
            {"COOL-PELT-100W": 2, "COOL-PELT-200W": 2, "COOL-AC-1000W": 2, "HEX-AIR2AIR-35W": 1},
        ),
        (
            "Q30",
            "monitor stuffy conference room air freshness so ventilation kicks in automatically",
            "semantic_intent",
            {"CO2-NDIR-ZIG-MAT": 2, "CO2-LORA-EINK": 2, "PM25-MODB-WALL": 1},
        ),

        # --- 3. attribute_spec (15 queries: multi-constraint spec filtering) ---
        (
            "Q31",
            "24V 240W redundant DIN rail power supply ORing",
            "attribute_spec",
            {"DRP-24V240W-RED": 2, "DRP-24V480W-RED": 1, "ORING-24V-40A": 1, "DRP-24V240W-S1": 1},
        ),
        (
            "Q32",
            "IP67 waterproof outdoor 8 port PoE switch M12 SFP",
            "attribute_spec",
            {"ISW-8POE-IP67": 2, "ISW-8POE-2SFP": 1},
        ),
        (
            "Q33",
            "4 channel 200MHz 12 bit bench oscilloscope",
            "attribute_spec",
            {"OSC-4CH-200M-LAB": 2, "OSC-4CH-500M-PRO": 1, "OSC-2CH-100M-LAB": 1},
        ),
        (
            "Q34",
            "1200 lb holding force fail safe electromagnetic door lock",
            "attribute_spec",
            {"MAG-LOCK-1200LB": 2, "MAG-LOCK-600LB": 1, "BRKT-ZL-1200": 1},
        ),
        (
            "Q35",
            "140W 4 port USB-C PD 3.1 GaN charger",
            "attribute_spec",
            {"GAN-140W-USBC-4P": 2, "GAN-240W-DESK-6P": 1, "GAN-65W-USBC-3P": 1},
        ),
        (
            "Q36",
            "316 stainless steel NEMA 4X enclosure 400x300x200",
            "attribute_spec",
            {"NEMA4X-403020-SS": 2, "NEMA4X-604025-SS": 1},
        ),
        (
            "Q37",
            "Class I Div 2 hazardous location 24V 240W DIN rail power supply",
            "attribute_spec",
            {"DRP-24V240W-EX": 2, "DRP-24V120W-EX": 1},
        ),
        (
            "Q38",
            "dual SIM 5G industrial cellular router WireGuard VPN",
            "attribute_spec",
            {"RTR-5G-DUALSIM": 2, "RTR-4G-LTE-DIN": 1},
        ),
        (
            "Q39",
            "3 channel linear low noise programmable DC bench power supply 30V 5A",
            "attribute_spec",
            {"BPSU-3CH-30V5A": 2},
        ),
        (
            "Q40",
            "25GbE dual port SFP28 PCIe server NIC RDMA",
            "attribute_spec",
            {"NIC-25G-DUAL-SFP28": 2, "DAC-25G-SFP28-2M": 1},
        ),
        (
            "Q41",
            "Thunderbolt 4 dock 96W charging dual 4K 2.5GbE",
            "attribute_spec",
            {"TB4-DOCK-96W-DUAL": 2, "DOCK-USBC-TRIPLE": 1},
        ),
        (
            "Q42",
            "4K 8MP outdoor PoE turret security camera 30m IR IP67",
            "attribute_spec",
            {"CAM-4K-TUR-IR30": 2, "CAM-4K-BUL-IR50": 1},
        ),
        (
            "Q43",
            "True RMS 600A AC DC clamp meter inrush CAT IV",
            "attribute_spec",
            {"CLAMP-TRMS-600A": 2, "DMM-HAND-IP67": 1},
        ),
        (
            "Q44",
            "75 percent low profile wireless mechanical keyboard QMK hot swap",
            "attribute_spec",
            {"KB-MECH-75-LP-WL": 2, "KB-TKL-80-SILENT": 1},
        ),
        (
            "Q45",
            "outdoor UV shielded Cat6A S/FTP 305m solid copper cable",
            "attribute_spec",
            {"CAT6A-SFTP-305M-BLK": 2, "CAT6-UTP-305M-GRY": 1},
        ),

        # --- 4. ambiguous_synonym (15 queries: colloquial/jargon phrasing) ---
        (
            "Q46",
            "compact fast power brick to charge MacBook Pro and phone together",
            "ambiguous_synonym",
            {"GAN-140W-USBC-4P": 2, "GAN-240W-DESK-6P": 2, "GAN-65W-USBC-3P": 1},
        ),
        (
            "Q47",
            "heat camera to spot hot circuit breakers and loose electrical lugs",
            "ambiguous_synonym",
            {"THERM-CAM-256-PRO": 2, "THERM-CAM-384-IND": 2},
        ),
        (
            "Q48",
            "copper to optical gigabit ethernet fiber converter box",
            "ambiguous_synonym",
            {"FMC-1G-RJ45-SFP": 2, "FMC-1G-POE-SC": 1},
        ),
        (
            "Q49",
            "no-touch water height gauge for storage tank",
            "ambiguous_synonym",
            {"USLV-420MA-4M": 2, "USLV-RS485-8M": 2, "RADAR-80G-20M": 1},
        ),
        (
            "Q50",
            "employee keycard badge tap reader for office door entry",
            "ambiguous_synonym",
            {"RFID-WIEG-NFC-IP65": 2, "RFID-KPAD-PIN-IP66": 2, "CTRL-DOOR-4P-POE": 1},
        ),
        (
            "Q51",
            "battery backup module for 24 volt PLC cabinet power rail",
            "ambiguous_synonym",
            {"DCUPS-24V-20A": 2, "DCUPS-24V-10A": 2, "BUF-24V-20A-CAP": 1},
        ),
        (
            "Q52",
            "twinax copper patch cable for 25G rack switch to server NIC",
            "ambiguous_synonym",
            {"DAC-25G-SFP28-2M": 2, "DAC-10G-SFPP-3M": 1},
        ),
        (
            "Q53",
            "wave hand contactless exit switch for magnetic door lock",
            "ambiguous_synonym",
            {"REX-TOUCH-IR": 2},
        ),
        (
            "Q54",
            "fast heat-up precision electronics soldering iron for SMD board rework",
            "ambiguous_synonym",
            {"SOLDER-ESD-120W": 2, "HOTAIR-REWORK-1KW": 1},
        ),
        (
            "Q55",
            "stack light beacon tower with alarm horn for factory machine status",
            "ambiguous_synonym",
            {"TOWER-LED-3SEG": 2},
        ),
        (
            "Q56",
            "long fiber optic DisplayPort cord for 4K 144Hz monitor across room",
            "ambiguous_synonym",
            {"DP14-AOC-15M": 2, "HDMI21-AOC-10M": 1},
        ),
        (
            "Q57",
            "hardware two-factor security token key for GitHub and SSH login",
            "ambiguous_synonym",
            {"YUBI-FIDO2-USBC": 2},
        ),
        (
            "Q58",
            "camera that reads car license plates and opens parking gate automatically",
            "ambiguous_synonym",
            {"CAM-ANPR-LPR": 2, "CAM-4K-BUL-IR50": 1},
        ),
        (
            "Q59",
            "clamp-on current sensor for energy metering without disconnecting power wires",
            "ambiguous_synonym",
            {"CT-SPLIT-200A": 2, "CLAMP-TRMS-600A": 1},
        ),
        (
            "Q60",
            "wireless weatherproof gateway for long-range battery IoT field sensors",
            "ambiguous_synonym",
            {"LORA-GW-IP67": 2, "RTR-5G-DUALSIM": 1},
        ),
    ]

    return [
        QrelQuery(query_id=qid, query=q, category=cat, relevance=rel)  # type: ignore[arg-type]
        for qid, q, cat, rel in raw_queries
    ]


def validate_dataset(products: list[Product], qrels: list[QrelQuery]) -> None:
    if len(products) != 320:
        raise ValueError(f"Expected 320 products, got {len(products)}")
    if len(qrels) != 60:
        raise ValueError(f"Expected 60 qrels, got {len(qrels)}")

    pids = [p.product_id for p in products]
    skus = [p.sku for p in products]
    if len(set(pids)) != len(pids):
        raise ValueError("Duplicate product_id detected in catalog")
    if len(set(skus)) != len(skus):
        raise ValueError("Duplicate SKU detected in catalog")

    sku_set = set(skus)
    cat_counts: dict[str, int] = {}
    qids = set()
    for q in qrels:
        if q.query_id in qids:
            raise ValueError(f"Duplicate query_id: {q.query_id}")
        qids.add(q.query_id)
        cat_counts[q.category] = cat_counts.get(q.category, 0) + 1
        if not q.relevance:
            raise ValueError(f"Empty relevance map for {q.query_id}")
        for sku, grade in q.relevance.items():
            if sku not in sku_set:
                raise ValueError(f"Qrel {q.query_id} references unknown SKU '{sku}'")
            if grade not in (1, 2):
                raise ValueError(f"Qrel {q.query_id} has invalid relevance grade {grade}")

    expected_cats = {
        "exact_sku_code": 15,
        "semantic_intent": 15,
        "attribute_spec": 15,
        "ambiguous_synonym": 15,
    }
    if cat_counts != expected_cats:
        raise ValueError(f"Expected balanced query categories {expected_cats}, got {cat_counts}")


def save_dataset(data_dir: Path = DATA_DIR) -> tuple[list[Product], list[QrelQuery]]:
    products = _make_catalog()
    qrels = _make_qrels()
    validate_dataset(products, qrels)

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "catalog.json").write_text(
        json.dumps([p.model_dump() for p in products], indent=2),
        encoding="utf-8",
    )
    (data_dir / "qrels.json").write_text(
        json.dumps([q.model_dump() for q in qrels], indent=2),
        encoding="utf-8",
    )
    return products, qrels


def load_or_generate_dataset(data_dir: Path = DATA_DIR) -> tuple[list[Product], list[QrelQuery]]:
    catalog_path = data_dir / "catalog.json"
    qrels_path = data_dir / "qrels.json"
    if catalog_path.exists() and qrels_path.exists():
        products = [
            Product.model_validate(item)
            for item in json.loads(catalog_path.read_text(encoding="utf-8"))
        ]
        qrels = [
            QrelQuery.model_validate(item)
            for item in json.loads(qrels_path.read_text(encoding="utf-8"))
        ]
        validate_dataset(products, qrels)
        return products, qrels
    return save_dataset(data_dir)
