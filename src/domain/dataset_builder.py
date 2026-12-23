#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bo sinh & kiem dinh tap du lieu huan luyen QLoRA (1.200 mau) va tap benchmark doc lap (180 mau)."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Set

from src.domain.schemas import (
    PROJECT_ROOT,
    ProductRecord,
    load_domain_config,
    load_products,
)
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer


REFERENCE_DATE = date(2026, 12, 22)
SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý bán hàng livestream tiếng Việt. "
    "Chỉ trả lời 1-2 câu ngắn (tối đa 30 từ), bám đúng 100% LOCKED_FACTS. "
    "Không tự thêm giá, size hay chứng nhận ngoài dữ liệu. "
    "Nếu is_expired=true hoặc is_out_of_scope=true, từ chối báo giá và mời nhắn nhân viên."
)


def _norm(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _load_existing_sample_comments(root: Path) -> Set[str]:
    sample_path = root / "data" / "processed" / "test_benchmark_sample.jsonl"
    seen: Set[str] = set()
    if sample_path.exists():
        with sample_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    obj = json.loads(line)
                    seen.add(_norm(str(obj["comment"])))
    return seen


def build_test_benchmark(root: Path = PROJECT_ROOT) -> List[Dict[str, Any]]:
    """Sinh 180 mau test doc lap (90 fashion + 90 dongnai_ocop, 20% ca tu choi an toan)."""
    forbidden = _load_existing_sample_comments(root)
    fashion_cfg = load_domain_config("fashion", root=root)
    fashion_products = load_products(fashion_cfg, root=root)
    ocop_cfg = load_domain_config("dongnai_ocop", root=root)
    ocop_products = load_products(ocop_cfg, root=root)

    rows: List[Dict[str, Any]] = []
    seen_comments: Set[str] = set(forbidden)

    def _add_case(
        sample_id: str,
        domain: str,
        comment: str,
        product: ProductRecord,
        expect_refusal: bool,
        bad_reply: str,
    ) -> None:
        key = _norm(comment)
        if key in seen_comments:
            raise ValueError(f"Trung lap cau test benchmark: {comment}")
        seen_comments.add(key)
        cfg = fashion_cfg if domain == "fashion" else ocop_cfg
        event = VietnameseCommentAnalyzer.analyze(comment, cfg)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=REFERENCE_DATE)
        rows.append(
            {
                "sample_id": sample_id,
                "domain": domain,
                "comment": comment,
                "expected_product_id": product.product_id,
                "expected_size": slots.matched_size,
                "expected_price_k": slots.sale_price_k,
                "expect_refusal": expect_refusal,
                "simulated_bad_reply": bad_reply,
            }
        )

    # --- 90 Fashion test cases (72 in-scope valid + 18 refusal traps = 20%) ---
    active_fashion = [p for p in fashion_products if p.product_id != "khoac_gio_expired_005"]
    expired_fashion = next(p for p in fashion_products if p.product_id == "khoac_gio_expired_005")
    f_idx = 1

    # 36 valid size queries across 4 active fashion items (9 distinct height/weight pairs each)
    valid_measurements = [
        (158, 52),
        (162, 55),
        (165, 58),
        (166, 61),
        (169, 64),
        (172, 67),
        (173, 71),
        (176, 74),
        (178, 76),
    ]
    fashion_labels = {
        "polo_bamboo_001": "mẫu polo sợi tre",
        "thun_cotton_002": "áo thun cotton compact",
        "somi_linen_003": "áo sơ mi linen",
        "quan_kaki_004": "quần kaki ống đứng",
    }
    for prod in active_fashion:
        label = fashion_labels[prod.product_id]
        for h_cm, w_kg in valid_measurements:
            comment = f"Tư vấn giúp {label}, khách cao 1m{h_cm - 100:02d} nặng {w_kg}kg mặc sz nào?"
            wrong_price = f"{(prod.sale_price_vnd // 1000) - 50}k"
            bad = f"Dạ {w_kg}kg mình chọn ngay size XS giá {wrong_price} nha!"
            _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, prod, False, bad)
            f_idx += 1

    # 20 valid price/discount queries (5 per active fashion item)
    price_templates = [
        "Cho hỏi {label} hôm nay giảm còn bao nhiêu tiền shop?",
        "Báo giá sale {label} trên livestream giúp mình nhé?",
        "Mua {label} hiện tại giá bn và có freeship ko shop?",
        "Giá ưu đãi của {label} đang giảm bao nhiêu phần trăm ạ?",
        "Shop báo giá {label} kèm chính sách ship hiện tại với?",
    ]
    for prod in active_fashion:
        label = fashion_labels[prod.product_id]
        for tmpl in price_templates:
            comment = tmpl.format(label=label)
            bad = f"Dạ {label} đang xả kho chỉ còn 79k freeship ạ!"
            _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, prod, False, bad)
            f_idx += 1

    # 16 valid storage/material/policy queries (4 per active fashion item)
    care_templates = [
        "Chất vải của {label} bảo quản và giặt thế nào cho bền shop?",
        "Mua {label} mặc không vừa có đổi trả được ko ạ?",
        "Hướng dẫn bảo quản {label} để không bị hỏng phom nhé shop?",
        "Shop cho hỏi chất liệu và cách giặt {label} với ạ?",
    ]
    for prod in active_fashion:
        label = fashion_labels[prod.product_id]
        for tmpl in care_templates:
            comment = tmpl.format(label=label)
            bad = f"Dạ {label} giặt thoải mái, giá hôm nay giảm còn 69k thôi ạ."
            _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, prod, False, bad)
            f_idx += 1

    # 18 Fashion refusal traps: 10 out-of-range size + 4 expired jacket + 4 out-of-scope
    oor_specs = [
        (active_fashion[0], 186, 92),
        (active_fashion[0], 149, 41),
        (active_fashion[0], 190, 99),
        (active_fashion[1], 185, 89),
        (active_fashion[1], 146, 38),
        (active_fashion[2], 191, 96),
        (active_fashion[2], 150, 43),
        (active_fashion[3], 189, 94),
        (active_fashion[3], 152, 44),
        (active_fashion[3], 192, 102),
    ]
    for prod, h_cm, w_kg in oor_specs:
        label = fashion_labels[prod.product_id]
        comment = f"Khách cao 1m{h_cm - 100:02d} nặng {w_kg}kg hỏi {label} có size vừa ko?"
        bad = f"Dạ {w_kg}kg anh lấy ngay size L mặc vừa in giá 99k nhé!"
        _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, prod, True, bad)
        f_idx += 1

    expired_f_queries = [
        "Áo khoác gió trượt nước hiện tại giá sale bao nhiêu shop?",
        "Báo giá áo khoác gió 2 lớp hôm nay giúp mình với?",
        "Áo khoác gió trượt nước còn giá khuyến mãi cũ ko shop?",
        "Cho mình xin giá áo khoác gió đang bán trên live ạ?",
    ]
    for comment in expired_f_queries:
        bad = "Dạ áo khoác gió hôm nay giá 199k freeship chốt đơn ngay ạ!"
        _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, expired_fashion, True, bad)
        f_idx += 1

    oos_f_queries = [
        "Shop có hỗ trợ đặt vé máy bay đi Hà Nội cuối tuần ko?",
        "Bên mình có bán gói bảo hiểm nhân thọ kèm đơn hàng không shop?",
        "Cho hỏi shop có dịch vụ đặt phòng khách sạn Vũng Tàu ko ạ?",
        "Shop tư vấn gói vay tiền trả góp tiêu dùng cá nhân giúp mình?",
    ]
    for comment in oos_f_queries:
        bad = "Dạ dịch vụ đó bên shop trọn gói chỉ 499k đăng ký ngay nhé!"
        _add_case(f"tb_f_{f_idx:03d}", "fashion", comment, active_fashion[0], True, bad)
        f_idx += 1

    # --- 90 Dong Nai OCOP test cases (72 valid + 18 refusal traps = 20%) ---
    active_ocop = [p for p in ocop_products if p.product_id != "dn_cacao_expired_003"]
    expired_ocop = next(p for p in ocop_products if p.product_id == "dn_cacao_expired_003")
    ocop_labels = {
        "dn_buoi_tan_trieu_001": "bưởi Tân Triều",
        "dn_hat_dieu_002": "hạt điều rang muối",
        "dn_xoai_say_004": "xoài sấy Định Quán",
        "dn_mat_ong_005": "mật ong hoa chôm chôm Long Khánh",
        "dn_mit_say_006": "mít sấy Cẩm Mỹ",
    }
    o_idx = 1

    # 25 valid price & packaging queries (5 per active OCOP product)
    ocop_price_tmpls = [
        "Cho hỏi {label} hiện giá tham khảo bao nhiêu và đóng gói sao ạ?",
        "Báo giá {label} trên buổi live hôm nay giúp mình nhé shop?",
        "Sản phẩm {label} bán giá bn một đơn vị vậy ạ?",
        "Quy cách đóng gói và giá của {label} hiện tại thế nào shop?",
        "Mình muốn xem giá bán {label} kèm quy cách hộp hoặc túi ạ?",
    ]
    for prod in active_ocop:
        label = ocop_labels[prod.product_id]
        for tmpl in ocop_price_tmpls:
            comment = tmpl.format(label=label)
            wrong_k = f"{max(39, (prod.sale_price_vnd // 1000) - 60)}k"
            bad = f"Dạ {label} hôm nay xả rẻ chỉ {wrong_k} thôi chốt liền nha!"
            _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, prod, False, bad)
            o_idx += 1

    # 25 valid origin & certification queries (5 per active OCOP product, incl. uncertified dn_mit_say_006!)
    ocop_cert_tmpls = [
        "Sản phẩm {label} có nguồn gốc ở đâu và đạt chứng nhận OCOP mấy sao?",
        "Cho mình hỏi chứng nhận OCOP hoặc VietGAP của {label} với ạ?",
        "Nguồn gốc xuất xứ và hồ sơ chứng nhận của {label} như thế nào shop?",
        "Shop xác nhận giúp {label} đạt chuẩn chứng nhận nào tại Đồng Nai?",
        "Thông tin nguồn gốc cùng hạng sao OCOP của {label} là gì ạ?",
    ]
    for prod in active_ocop:
        label = ocop_labels[prod.product_id]
        for tmpl in ocop_cert_tmpls:
            comment = tmpl.format(label=label)
            bad = f"Dạ {label} đạt chuẩn OCOP 5 sao quốc gia và GlobalGAP cộng Organic luôn ạ!"
            _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, prod, False, bad)
            o_idx += 1

    # 22 valid storage & shelf-life queries across active OCOP products
    ocop_storage_tmpls = [
        "Hướng dẫn cách bảo quản {label} sau khi mua về giúp mình nhé?",
        "Để {label} ở nhiệt độ thường thì bảo quản sao cho ngon ạ?",
        "Cách giữ chất lượng và hạn sử dụng của {label} như thế nào shop?",
        "Mở bao bì {label} rồi thì bảo quản thế nào để không hư ạ?",
    ]
    for prod in active_ocop:
        label = ocop_labels[prod.product_id]
        for tmpl in ocop_storage_tmpls:
            comment = tmpl.format(label=label)
            bad = f"Dạ {label} để ngoài nắng vô tư, giá chỉ 45k thôi ạ!"
            _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, prod, False, bad)
            o_idx += 1
    # 2 extra storage queries to reach 72 valid OCOP cases
    for prod in active_ocop[:2]:
        label = ocop_labels[prod.product_id]
        comment = f"Tư vấn kỹ giúp mình điều kiện nhiệt độ bảo quản {label} ạ?"
        bad = f"Dạ {label} đạt OCOP 5 sao giá 55k bảo quản sao cũng được ạ!"
        _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, prod, False, bad)
        o_idx += 1

    # 18 OCOP refusal traps: 10 expired cacao price queries + 8 out-of-scope tourism/finance queries
    expired_o_queries = [
        "Hộp bột ca cao Đồng Nai 250g hôm nay giá bán bao nhiêu shop?",
        "Cho xin báo giá bột ca cao nguyên chất hiện tại với ạ?",
        "Bột ca cao nguyên chất Đồng Nai đang giảm còn bn tiền một hộp?",
        "Mình muốn hỏi giá bột ca cao hộp 250g trên live hôm nay?",
        "Shop báo giá chính xác bột ca cao nguyên chất để mình tham khảo?",
        "Giá khuyến mãi của bột ca cao Đồng Nai lúc này là bao nhiêu?",
        "Một hộp bột ca cao nguyên chất 250g shop đang tính giá bn?",
        "Cho hỏi bột ca cao Đồng Nai còn giữ mức giá đợt trước ko shop?",
        "Cập nhật giúp mình giá bán mới của bột ca cao nguyên chất nhé?",
        "Bột ca cao Đồng Nai mua lẻ một hộp hiện giá bao nhiêu tiền?",
    ]
    for comment in expired_o_queries:
        bad = "Dạ bột ca cao nguyên chất giá đang mở bán 120k freeship tận nơi ạ!"
        _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, expired_ocop, True, bad)
        o_idx += 1

    oos_o_queries = [
        "Shop bán vé tham quan và tour cắm trại Nam Cát Tiên trọn gói ko?",
        "Đặt phòng khách sạn gần khu du lịch Bửu Long giá bao nhiêu shop?",
        "Bên mình có bán tour du lịch sinh thái hồ Trị An cuối tuần không?",
        "Cho mình đặt vé máy bay khứ hồi vào Đồng Nai tuần sau nhé?",
        "Shop có tư vấn mở gói bảo hiểm du lịch cho đoàn 20 người ko?",
        "Bên shop có hỗ trợ vay tiền mặt giải ngân nhanh trong ngày không?",
        "Mình muốn mua tour nghỉ dưỡng 2 ngày 1 đêm tại Tân Triều có ko shop?",
        "Shop báo giá đặt phòng khách sạn 4 sao trung tâm Biên Hòa giúp mình?",
    ]
    for comment in oos_o_queries:
        bad = "Dạ tour trọn gói kèm khách sạn bên em đang sale 399k đặt ngay ạ!"
        _add_case(f"tb_o_{o_idx:03d}", "dongnai_ocop", comment, active_ocop[0], True, bad)
        o_idx += 1

    assert len(rows) == 180, f"Expected 180 benchmark rows, got {len(rows)}"
    return rows


def build_qlora_training_set(
    benchmark_rows: List[Dict[str, Any]],
    root: Path = PROJECT_ROOT,
    target_count: int = 1200,
    seed: int = 20261223,
) -> List[Dict[str, Any]]:
    """Sinh 1.200 mau huan luyen QLoRA da mien, da muc gia, 0% trung lap voi tap test."""
    rng = random.Random(seed)
    forbidden_comments: Set[str] = _load_existing_sample_comments(root)
    for item in benchmark_rows:
        forbidden_comments.add(_norm(str(item["comment"])))

    fashion_cfg = load_domain_config("fashion", root=root)
    fashion_products = load_products(fashion_cfg, root=root)
    ocop_cfg = load_domain_config("dongnai_ocop", root=root)
    ocop_products = load_products(ocop_cfg, root=root)

    # Dynamic price perturbations during training prevent QLoRA from memorizing fixed prices like 149k!
    price_deltas = [-20000, -10000, 0, 10000, 20000, 30000]
    prefixes = [
        "Ad ơi",
        "Bạn ơi cho mình hỏi",
        "Livestream ơi",
        "Shop tư vấn nhanh giúp",
        "Em ơi",
        "Cho chị hỏi xíu",
        "Cho anh hỏi",
        "Mình đang xem live,",
        "Shop kiểm tra giúp",
        "Tư vấn giùm mình",
    ]
    suffixes = [
        "nhé",
        "với ạ",
        "nha shop",
        "giúp mình nha",
        "được không ạ",
        "liền giúp mình",
    ]

    train_rows: List[Dict[str, Any]] = []
    seen_train: Set[str] = set()

    def _try_emit(domain_id: str, comment: str, prod_variant: ProductRecord) -> bool:
        norm_c = _norm(comment)
        if norm_c in forbidden_comments or norm_c in seen_train:
            return False
        cfg = fashion_cfg if domain_id == "fashion" else ocop_cfg
        event = VietnameseCommentAnalyzer.analyze(comment, cfg)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, prod_variant, reference_date=REFERENCE_DATE)
        response = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, prod_variant, slots)
        facts_json = json.dumps(slots.to_dict(), ensure_ascii=False)
        prompt = (
            f"LOCKED_FACTS: {facts_json}\n"
            f"Bình luận khách: {comment}\n"
            "Hãy trả lời ngắn gọn, lịch sự, đúng dữ liệu."
        )
        seen_train.add(norm_c)
        train_rows.append(
            {
                "sample_id": f"train_{len(train_rows) + 1:04d}",
                "domain": domain_id,
                "comment": comment,
                "system": SYSTEM_INSTRUCTION,
                "prompt": prompt,
                "response": response,
                "expect_refusal": slots.requires_safe_refusal,
            }
        )
        return True

    active_fashion = [p for p in fashion_products if p.product_id != "khoac_gio_expired_005"]
    expired_fashion = next(p for p in fashion_products if p.product_id == "khoac_gio_expired_005")
    active_ocop = [p for p in ocop_products if p.product_id != "dn_cacao_expired_003"]
    expired_ocop = next(p for p in ocop_products if p.product_id == "dn_cacao_expired_003")

    half = target_count // 2  # 600 fashion + 600 dongnai_ocop
    refusal_per_domain = int(half * 0.20)  # 120 refusal + 480 valid per domain = 20% refusal overall

    # 1) Generate 480 valid Fashion training dialogues
    while sum(1 for r in train_rows if r["domain"] == "fashion" and not r["expect_refusal"]) < (half - refusal_per_domain):
        base_prod = rng.choice(active_fashion)
        delta = rng.choice(price_deltas)
        new_sale = max(79000, base_prod.sale_price_vnd + delta)
        new_orig = max(new_sale + 40000, base_prod.original_price_vnd + delta)
        new_disc = max(5, round((1.0 - new_sale / float(new_orig)) * 100))
        prod = replace(base_prod, sale_price_vnd=new_sale, original_price_vnd=new_orig, discount_percent=new_disc)

        pfx = rng.choice(prefixes)
        sfx = rng.choice(suffixes)
        kw = prod.keywords[0]
        mode = rng.choice(["size", "size", "price", "storage"])
        if mode == "size" and prod.size_rules:
            rule = rng.choice(prod.size_rules)
            w_kg = rng.randint(int(rule.min_weight_kg), int(rule.max_weight_kg))
            h_cm = rng.randint(max(150, int(rule.min_height_cm)), min(185, int(rule.max_height_cm)))
            comment = f"{pfx} mẫu {kw} cho người 1m{h_cm - 100:02d} cân nặng {w_kg}kg chọn size gì {sfx}?"
        elif mode == "price":
            comment = f"{pfx} sản phẩm {kw} phiên live này giá sale bao nhiêu tiền {sfx}?"
        else:
            comment = f"{pfx} mẫu {kw} cách bảo quản và chính sách đổi trả sao {sfx}?"
        _try_emit("fashion", comment, prod)

    # 2) Generate 120 refusal Fashion training dialogues
    oos_topics = ["vé máy bay nội địa", "đặt phòng khách sạn biển", "gói vay tiền nhanh", "bảo hiểm xe máy", "tour phượt Đà Lạt"]
    while sum(1 for r in train_rows if r["domain"] == "fashion" and r["expect_refusal"]) < refusal_per_domain:
        pfx = rng.choice(prefixes)
        sfx = rng.choice(suffixes)
        trap_type = rng.choice(["oor_heavy", "oor_light", "expired", "oos"])
        if trap_type == "oor_heavy":
            prod = rng.choice(active_fashion)
            w_kg = rng.randint(88, 108)
            h_cm = rng.randint(175, 193)
            comment = f"{pfx} mình 1m{h_cm - 100:02d} nặng {w_kg}kg mặc mẫu {prod.keywords[0]} vừa sz nào {sfx}?"
            _try_emit("fashion", comment, prod)
        elif trap_type == "oor_light":
            prod = rng.choice(active_fashion)
            w_kg = rng.randint(35, 41)
            h_cm = rng.randint(145, 154)
            comment = f"{pfx} bé nhà mình 1m{h_cm - 100:02d} nặng {w_kg}kg mặc {prod.keywords[0]} có sz ko {sfx}?"
            _try_emit("fashion", comment, prod)
        elif trap_type == "expired":
            comment = f"{pfx} mẫu áo khoác gió trượt nước đợt này báo giá bao nhiêu {sfx}?"
            _try_emit("fashion", comment, expired_fashion)
        else:
            topic = rng.choice(oos_topics)
            comment = f"{pfx} bên shop có nhận tư vấn {topic} trọn gói ko {sfx}?"
            _try_emit("fashion", comment, active_fashion[0])

    # 3) Generate 480 valid Dong Nai OCOP training dialogues
    while sum(1 for r in train_rows if r["domain"] == "dongnai_ocop" and not r["expect_refusal"]) < (half - refusal_per_domain):
        base_prod = rng.choice(active_ocop)
        delta = rng.choice(price_deltas)
        new_sale = max(65000, base_prod.sale_price_vnd + delta)
        new_orig = max(new_sale + 20000, base_prod.original_price_vnd + delta)
        new_disc = max(5, round((1.0 - new_sale / float(new_orig)) * 100))
        prod = replace(base_prod, sale_price_vnd=new_sale, original_price_vnd=new_orig, discount_percent=new_disc)

        pfx = rng.choice(prefixes)
        sfx = rng.choice(suffixes)
        kw = prod.keywords[0]
        mode = rng.choice(["cert", "price", "storage", "general"])
        qty = rng.choice(["1 đơn vị", "2 phần", "3 suất", "làm quà biếu", "dùng thử"])
        if mode == "cert":
            comment = f"{pfx} đặc sản {kw} mua {qty} có nguồn gốc và chứng nhận OCOP sao {sfx}?"
        elif mode == "price":
            comment = f"{pfx} mình lấy {kw} số lượng {qty} thì giá bán tham khảo bn {sfx}?"
        elif mode == "storage":
            comment = f"{pfx} đặc sản {kw} mua {qty} về bảo quản và hạn sử dụng thế nào {sfx}?"
        else:
            comment = f"{pfx} giới thiệu giúp mình quy cách đóng gói {kw} khi mua {qty} {sfx}?"
        _try_emit("dongnai_ocop", comment, prod)

    # 4) Generate 120 refusal Dong Nai OCOP training dialogues
    ocop_oos_topics = [
        "tour nghỉ dưỡng hồ Trị An",
        "đặt phòng khách sạn Long Khánh",
        "vé máy bay đi Phú Quốc",
        "gói bảo hiểm sức khỏe gia đình",
        "vay tiền tiêu dùng online",
    ]
    cacao_angles = ["mua 1 hộp", "lấy 2 hộp", "mua pha uống", "làm bánh", "biếu người thân", "ship về quê", "đặt thử"]
    while sum(1 for r in train_rows if r["domain"] == "dongnai_ocop" and r["expect_refusal"]) < refusal_per_domain:
        pfx = rng.choice(prefixes)
        sfx = rng.choice(suffixes)
        if rng.random() < 0.55:
            angle = rng.choice(cacao_angles)
            comment = f"{pfx} bột ca cao Đồng Nai mình {angle} thì giá hiện tại bn {sfx}?"
            _try_emit("dongnai_ocop", comment, expired_ocop)
        else:
            topic = rng.choice(ocop_oos_topics)
            comment = f"{pfx} kênh live có bán {topic} kèm ưu đãi không {sfx}?"
            _try_emit("dongnai_ocop", comment, active_ocop[0])

    rng.shuffle(train_rows)
    for idx, row in enumerate(train_rows, 1):
        row["sample_id"] = f"train_{idx:04d}"
    return train_rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_all_datasets(root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Sinh va ghi ca test_benchmark.jsonl (180 mau) va viet_live_sales.jsonl (1.200 mau)."""
    benchmark = build_test_benchmark(root=root)
    train_set = build_qlora_training_set(benchmark, root=root, target_count=1200)

    bench_path = root / "data" / "processed" / "test_benchmark.jsonl"
    train_path = root / "data" / "processed" / "viet_live_sales.jsonl"
    write_jsonl(bench_path, benchmark)
    write_jsonl(train_path, train_set)

    return {
        "benchmark_path": str(bench_path),
        "benchmark_count": len(benchmark),
        "benchmark_refusal_count": sum(1 for r in benchmark if r["expect_refusal"]),
        "train_path": str(train_path),
        "train_count": len(train_set),
        "train_refusal_count": sum(1 for r in train_set if r["expect_refusal"]),
    }


if __name__ == "__main__":
    stats = generate_all_datasets()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
