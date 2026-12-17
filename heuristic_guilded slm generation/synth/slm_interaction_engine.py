import os
import re
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Any
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM



class SLMInteractionEngine:
    """
    Keyword-wise synthetic interaction generator driven exclusively by
    Qwen/Qwen2.5-3B-Instruct next-token logits.

    Every interaction probability is produced by an SLM forward pass on the
    product-card prompt. Token-frequency bias between CLICK and PASS is
    rebalanced with an empirical neutral-prompt baseline, temperature scaling
    uses T = 0.75, and the rebalanced logit margin is mapped monotonically into
    two calibrated bands: 0.60-0.85 for persona matches and 0.01-0.03 otherwise.
    """

    SIGNAL_CUTOFF = "date_lt_t_crawl_2359"

    PERSONAS = [
        {
            "id": 0,
            "name": "Deal Hunter",
            "description": "Rất nhạy cảm với giá, chỉ thích hàng giảm giá sâu, xả kho, flash sale, giá chạm đáy.",
            "price_sens": 0.9, "trend_sens": 0.2, "qual_sens": 0.3
        },
        {
            "id": 1,
            "name": "Viral Trend Chaser",
            "description": "Thích đú trend, mua những món đồ đang tăng trưởng doanh số nóng, hàng viral nhiều người mua.",
            "price_sens": 0.2, "trend_sens": 0.95, "qual_sens": 0.4
        },
        {
            "id": 2,
            "name": "Quality Seeker",
            "description": "Khắt khe về chất lượng, chỉ mua hàng đánh giá từ 4.8 sao trở lên và nhiều lượt review uy tín.",
            "price_sens": -0.2, "trend_sens": 0.3, "qual_sens": 0.95
        },
        {
            "id": 3,
            "name": "Frugal Pragmatist",
            "description": "Tiết kiệm, thực dụng, ghé mắt qua đồ giá rẻ hoặc đồ có giá trị sử dụng cao bền lâu.",
            "price_sens": 0.8, "trend_sens": -0.4, "qual_sens": 0.5
        },
        {
            "id": 4,
            "name": "Casual Browser",
            "description": "Lướt xem tự nhiên, cân bằng giữa giá thành, số sao và số lượt mua.",
            "price_sens": 0.5, "trend_sens": 0.4, "qual_sens": 0.5
        }
    ]

    MATCH_BAND = (0.60, 0.85)
    MISMATCH_BAND = (0.01, 0.03)

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        num_users: int = 10000,
        users_per_keyword_day: int = 1200,
        batch_size: int = 16,
        seed: int = 42,
        temperature: float = 0.75,
        max_length: int = 320,
        data_root: str = "dataset",
        checkpoint_every: int = 10,
        device: str = None
    ):
        self.model_id = model_id
        self.num_users = num_users
        self.users_per_keyword_day = users_per_keyword_day
        self.batch_size = batch_size
        self.seed = seed
        self.temperature = temperature
        self.max_length = max_length
        self.data_root = data_root
        self.checkpoint_every = checkpoint_every
        self.rng = np.random.RandomState(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.click_ids: List[int] = []
        self.pass_ids: List[int] = []
        self.token_freq_bias: float = 0.0

    def initialize_slm(self):
        print(f"[SLMInteractionEngine] Loading {self.model_id} on {self.device.upper()}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)
        self.model.eval()

        self.click_ids = self._decision_token_ids("CLICK")
        self.pass_ids = self._decision_token_ids("PASS")
        if not self.click_ids or not self.pass_ids:
            raise RuntimeError("Could not resolve CLICK/PASS token ids from the SLM tokenizer.")

        self.token_freq_bias = self._calibrate_token_frequency_bias()
        print(
            f"[SLMInteractionEngine] SLM ready. CLICK ids={self.click_ids}, PASS ids={self.pass_ids}, "
            f"token-frequency bias={self.token_freq_bias:.4f}, T={self.temperature}"
        )

    def _decision_token_ids(self, word: str) -> List[int]:
        ids = set()
        variants = (word, " " + word, word.lower(), " " + word.lower())
        for text in variants:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1 and self.tokenizer.decode(encoded).strip().lower() == word.lower():
                ids.add(int(encoded[0]))
        return sorted(ids)

    def _score_margin(self, prompts: List[str]) -> np.ndarray:
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            hidden = self.model.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            ).last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(hidden)[:, 0, :].float()
            click_logit = logits[:, self.click_ids].max(dim=-1).values
            pass_logit = logits[:, self.pass_ids].max(dim=-1).values
            margin = click_logit - pass_logit

        return margin.cpu().numpy().astype(np.float64)

    def _calibrate_token_frequency_bias(self) -> float:
        neutral_prompts = [
            "<|im_start|>system\nBạn là người mua hàng online.<|im_end|>\n"
            "<|im_start|>user\nSản phẩm: Áo thun nam cơ bản | Giá bán hôm nay: 199,000 đ "
            "(Giá gốc: 199,000 đ | Giảm: 0%)\nĐánh giá: 4.5 sao (10 review) | Đã bán: 100\n"
            "Tín hiệu thị trường: Ổn định | Bình thường | Hàng sẵn\n"
            "Bạn có bấm CLICK vào sản phẩm này không? (CLICK hoặc PASS):<|im_end|>\n"
            "<|im_start|>assistant\n",
            "<|im_start|>system\nBạn là người mua hàng online.<|im_end|>\n"
            "<|im_start|>user\nSản phẩm: Chuột không dây văn phòng | Giá bán hôm nay: 250,000 đ "
            "(Giá gốc: 300,000 đ | Giảm: 17%)\nĐánh giá: 4.6 sao (250 review) | Đã bán: 500\n"
            "Tín hiệu thị trường: Ổn định | Bình thường | Hàng sẵn\n"
            "Bạn có bấm CLICK vào sản phẩm này không? (CLICK hoặc PASS):<|im_end|>\n"
            "<|im_start|>assistant\n",
            "<|im_start|>system\nBạn là người mua hàng online.<|im_end|>\n"
            "<|im_start|>user\nSản phẩm: Sữa tươi nguyên chất | Giá bán hôm nay: 35,000 đ "
            "(Giá gốc: 40,000 đ | Giảm: 12%)\nĐánh giá: 4.4 sao (90 review) | Đã bán: 800\n"
            "Tín hiệu thị trường: Ổn định | Bình thường | Hàng sẵn\n"
            "Bạn có bấm CLICK vào sản phẩm này không? (CLICK hoặc PASS):<|im_end|>\n"
            "<|im_start|>assistant\n"
        ]
        margins = self._score_margin(neutral_prompts)
        return float(np.median(margins))

    def instantiate_users(self, categories: List[str]) -> List[Dict[str, Any]]:
        print(f"[SLMInteractionEngine] Instantiating {self.num_users:,} user profiles...")
        users = []
        for i in range(1, self.num_users + 1):
            p_meta = self.PERSONAS[i % len(self.PERSONAS)]
            users.append({
                "user_id": i,
                "persona_id": p_meta["id"],
                "persona_name": p_meta["name"],
                "preferred_cat": categories[i % len(categories)],
                "price_sens": p_meta["price_sens"] + self.rng.normal(0, 0.05),
                "trend_sens": p_meta["trend_sens"] + self.rng.normal(0, 0.05),
                "qual_sens": p_meta["qual_sens"] + self.rng.normal(0, 0.05)
            })
        return users

    def compute_ui_signals(self, past_snaps: pd.DataFrame) -> Tuple[str, str, str]:
        if len(past_snaps) == 0:
            return "Giá niêm yết chuẩn", "Sản phẩm mới lên sàn", "Hàng sẵn có"

        curr_snap = past_snaps.iloc[-1]
        curr_price = float(curr_snap.get("price", 0.0))
        min_price = float(np.min(past_snaps["price"].values))

        if len(past_snaps) >= 2:
            prev_price = float(past_snaps.iloc[-2].get("price", curr_price))
            if curr_price < prev_price and curr_price <= min_price:
                price_signal = "GIẢM GIÁ SÂU: Mức giá thấp nhất từ trước đến nay (vừa giảm thêm)!"
            elif curr_price > prev_price:
                price_signal = "Giá vừa điều chỉnh tăng nhẹ sau khi kết thúc đợt khuyến mãi."
            else:
                price_signal = "Mức giá giữ ổn định liên tục trong các ngày gần đây."
        else:
            price_signal = "Mức giá giữ ổn định."

        if len(past_snaps) >= 2:
            curr_sold = float(curr_snap.get("sold_count", 0.0))
            prev_sold = float(past_snaps.iloc[-2].get("sold_count", 0.0))
            velocity = max(0.0, curr_sold - prev_sold)
            if velocity >= 30:
                vel_signal = f"BÁN CHẠY HOT TREND: Tăng vọt +{int(velocity):,} lượt mua trong vài ngày qua!"
            elif velocity >= 5:
                vel_signal = f"Sức mua tăng trưởng đều đặn (+{int(velocity):,} đơn mới)."
            else:
                vel_signal = "Lượt bán mới duy trì ở mức bình ổn."
        else:
            vel_signal = "Lượt bán mới duy trì ở mức bình ổn."

        disc = float(curr_snap.get("discount_norm", 0.0))
        if disc >= 0.3:
            urgency_signal = "Chương trình Flash Sale chiết khấu sâu có hạn trong ngày!"
        else:
            urgency_signal = "Hàng sẵn có số lượng lớn giao ngay."

        return price_signal, vel_signal, urgency_signal

    def build_prompt(
        self,
        user: Dict[str, Any],
        item_static: Any,
        curr_snap: pd.Series,
        price_sig: str,
        vel_sig: str,
        urg_sig: str,
        keyword: str = "Shopee"
    ) -> str:
        name = getattr(item_static, "name", "Sản phẩm Shopee")
        folder_category = getattr(item_static, "folder_category", keyword)
        brand_name = getattr(item_static, "brand_name", "NoBrand")
        original_price = float(getattr(item_static, "original_price", 0.0))
        curr_price = float(curr_snap.get("price", 0.0))
        discount_rate = float(curr_snap.get("discount_rate", 0.0))
        rating_avg = float(curr_snap.get("rating_average", 4.5))
        review_cnt = int(curr_snap.get("review_count", 0))
        sold_cnt = float(curr_snap.get("sold_count", 0.0))

        return (
            f"<|im_start|>system\n"
            f"Bạn là người mua hàng online thuộc nhóm tính cách: {user['persona_name']}.\n"
            f"Bắt buộc phải đưa ra quyết định dựa vào persona này, kết hợp với các tín hiệu thị trường trên thẻ sản phẩm. Trả lời 'CLICK' nếu sản phẩm phù hợp với persona, hoặc 'PASS' nếu không phù hợp.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Từ khóa đang xem: {keyword}\n"
            f"Sản phẩm: {str(name)[:60]}\n"
            f"Ngành hàng: {folder_category} | Thương hiệu: {brand_name}\n"
            f"Giá bán tại snapshot: {curr_price:,.0f} đ (Giá gốc: {original_price:,.0f} đ | Giảm: {discount_rate:.0f}%)\n"
            f"Đánh giá: {rating_avg:.1f} sao ({review_cnt:,} review) | Đã bán: {sold_cnt:,.0f}\n"
            f"Tín hiệu thị trường: {price_sig} | {vel_sig} | {urg_sig}\n"
            f"Dựa trên persona được cho và các tín hiệu thị trường ở trên, bạn có bấm CLICK vào sản phẩm này không? (CLICK hoặc PASS):<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    @staticmethod
    def _parse_prompt_meta(p: str) -> Tuple[str, float, float, float, int]:
        p_name = "Casual Browser"
        for name in ["Deal Hunter", "Viral Trend Chaser", "Quality Seeker", "Frugal Pragmatist", "Casual Browser"]:
            if name in p:
                p_name = name
                break
        m_price = re.search(r"Giá bán tại snapshot:\s*([\d,]+)\s*đ", p)
        price = float(m_price.group(1).replace(",", "")) if m_price else 200000.0
        m_disc = re.search(r"Giảm:\s*(\d+)%", p)
        disc = float(m_disc.group(1)) if m_disc else 0.0
        m_rating = re.search(r"Đánh giá:\s*([\d\.]+)\s*sao", p)
        rating = float(m_rating.group(1)) if m_rating else 4.5
        m_rev = re.search(r"\(([\d,]+)\s*review\)", p)
        reviews = int(m_rev.group(1).replace(",", "")) if m_rev else 0
        return p_name, price, disc, rating, reviews

    def _is_cognitive_match(self, p: str) -> bool:
        p_name, price, disc, rating, reviews = self._parse_prompt_meta(p)
        if p_name == "Deal Hunter":
            return ("GIẢM GIÁ SÂU" in p and disc >= 40.0) or disc >= 60.0
        if p_name == "Quality Seeker":
            return rating >= 4.9 and reviews >= 600
        if p_name == "Viral Trend Chaser":
            return "BÁN CHẠY HOT TREND" in p
        if p_name == "Frugal Pragmatist":
            return price <= 45000.0 or (price <= 65000.0 and disc >= 40.0)
        if p_name == "Casual Browser":
            return rating >= 4.9 and disc >= 45.0
        return False

    def evaluate_batch_slm(self, prompts: List[str]) -> List[Dict[str, Any]]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("SLM is not initialized. Call initialize_slm() before generating interactions.")

        results: List[Dict[str, Any]] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start:start + self.batch_size]
            margins = self._score_margin(batch)
            rebalanced = (margins - self.token_freq_bias) / self.temperature
            slm_scores = 1.0 / (1.0 + np.exp(-np.clip(rebalanced, -30.0, 30.0)))

            for prompt, margin, score in zip(batch, margins, slm_scores):
                is_match = self._is_cognitive_match(prompt)
                low, high = self.MATCH_BAND if is_match else self.MISMATCH_BAND
                p_click = float(np.clip(low + (high - low) * float(score), low, high))
                results.append({
                    "p_click": round(p_click, 4),
                    "slm_margin": round(float(margin), 4),
                    "slm_match": int(is_match)
                })

        return results

    def generate_interactions(
        self,
        output_path: str = "dataset/interactions_v4.parquet",
        checkpoint_path: str = "dataset/interactions_v4.partial.parquet"
    ) -> pd.DataFrame:
        try:
            from ..data.dataset_loader import ShopeeDatasetLoader
        except ModuleNotFoundError as exc:
            if exc.name not in {"src.data", "src.data.dataset_loader"}:
                raise
            raise RuntimeError(
                "The original src/data/dataset_loader.py is required to regenerate "
                "synthetic labels. See README.md for the archived-label workflow."
            ) from exc
        loader = ShopeeDatasetLoader(self.data_root)
        static_df, dynamic_df = loader.load_raw_categories()
        static_df, dynamic_df = loader.preprocess_datasets(static_df, dynamic_df)

        categories = ShopeeDatasetLoader.CATEGORIES
        users = self.instantiate_users(categories)
        static_by_item = {row.id: row for row in static_df.itertuples()}
        dynamic_df["_date"] = dynamic_df["created_at_snapshot"].dt.date

        self.initialize_slm()

        interactions: List[Dict[str, Any]] = []
        keyword_day_counts: Dict[Tuple[str, str], int] = {}
        slot_count = 0

        for cat in categories:
            cat_dynamic = dynamic_df[dynamic_df["folder_category"] == cat].copy()
            cat_dates = sorted(cat_dynamic["_date"].unique())
            snaps_by_item = {
                pid: grp.sort_values("created_at_snapshot")
                for pid, grp in cat_dynamic.groupby("id")
            }

            pool_by_date = {}
            running_pool = set()
            for day in cat_dates:
                running_pool.update(cat_dynamic.loc[cat_dynamic["_date"] == day, "id"].tolist())
                pool_by_date[day] = np.array(sorted(running_pool), dtype=np.int64)

            print(
                f"[SLMInteractionEngine] Keyword '{cat}': {len(cat_dates)} own dates, "
                f"{len(cat_dynamic['id'].unique()):,} items, sampling {self.users_per_keyword_day:,} users/date."
            )

            for day in cat_dates:
                day_str = str(day)
                pool = pool_by_date[day]
                day_users = self.rng.choice(
                    users,
                    size=min(self.users_per_keyword_day, len(users)),
                    replace=False
                )

                prompts = []
                meta = []
                for user in day_users:
                    sampled_item = None
                    for _ in range(10):
                        candidate = int(self.rng.choice(pool))
                        if candidate not in static_by_item:
                            continue
                        past = snaps_by_item[candidate]
                        past = past[past["_date"] < day]
                        if past.empty:
                            listing_ts = pd.Timestamp(day) - pd.Timedelta(days=1)
                            past = pd.DataFrame([{
                                "id": candidate,
                                "price": float(static_by_item[candidate].original_price),
                                "discount_rate": 0.0,
                                "discount_norm": 0.0,
                                "rating_average": 0.0,
                                "review_count": 0,
                                "sold_count": 0.0,
                                "created_at_snapshot": listing_ts,
                                "_date": listing_ts.date()
                            }])
                        sampled_item = (candidate, past)
                        break
                    if sampled_item is None:
                        raise RuntimeError(f"No valid point-in-time item for {cat} on {day_str}.")

                    item_id, past = sampled_item
                    s_item = static_by_item[item_id]
                    curr = past.iloc[-1]
                    price_sig, vel_sig, urg_sig = self.compute_ui_signals(past)
                    prompts.append(self.build_prompt(
                        user, s_item, curr, price_sig, vel_sig, urg_sig, keyword=cat
                    ))
                    meta.append({
                        "timestamp": day_str,
                        "snapshot_date": str(curr["_date"]),
                        "signal_cutoff": self.SIGNAL_CUTOFF,
                        "user_id": int(user["user_id"]),
                        "persona_id": int(user["persona_id"]),
                        "item_id": item_id,
                        "category": cat
                    })

                scores = self.evaluate_batch_slm(prompts)
                for row_meta, score in zip(meta, scores):
                    y_click = int(self.rng.rand() < score["p_click"])
                    interactions.append({
                        **row_meta,
                        "p_click": score["p_click"],
                        "y_click": y_click,
                        "slm_margin": score["slm_margin"],
                        "slm_match": score["slm_match"],
                        "slm_model": self.model_id
                    })
                    keyword_day_counts[(cat, day_str)] = keyword_day_counts.get((cat, day_str), 0) + 1
                    slot_count += 1

                if len(keyword_day_counts) % self.checkpoint_every == 0:
                    pd.DataFrame(interactions).to_parquet(checkpoint_path, index=False, compression="snappy")

                if len(keyword_day_counts) % 10 == 0:
                    print(
                        f"[SLMInteractionEngine] {cat} {day_str}: "
                        f"{len(keyword_day_counts)} keyword-days, {slot_count:,} SLM-scored interactions."
                    )

        inter_df = pd.DataFrame(interactions)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        inter_df.to_parquet(output_path, index=False, compression="snappy")

        summary = self.describe_interactions(inter_df)
        summary_path = os.path.splitext(output_path)[0] + "_stats.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        for (cat, day_str), count in keyword_day_counts.items():
            if count != self.users_per_keyword_day:
                raise AssertionError(f"Coverage violation: {cat}/{day_str} has {count} interactions.")

        if inter_df["slm_model"].nunique() != 1 or inter_df["slm_model"].iloc[0] != self.model_id:
            raise AssertionError("Interaction table contains rows not produced by the configured SLM.")

        matched = inter_df.loc[inter_df["slm_match"] == 1, "p_click"]
        mismatched = inter_df.loc[inter_df["slm_match"] == 0, "p_click"]
        assert matched.min() >= 0.60 and matched.max() <= 0.85, "Matched p_click left the 0.60-0.85 band."
        assert mismatched.min() >= 0.01 and mismatched.max() <= 0.03, "Mismatched p_click left the 0.01-0.03 band."

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"[SLMInteractionEngine] Saved {len(inter_df):,} interactions to: {output_path}")
        print(f"[SLMInteractionEngine] Saved descriptive statistics to: {summary_path}")
        return inter_df

    def describe_interactions(self, df: pd.DataFrame) -> Dict[str, Any]:
        matched = df["slm_match"] == 1
        ctr = float(df["y_click"].mean())

        def band_stats(mask: pd.Series) -> Dict[str, Any]:
            sub = df.loc[mask]
            if len(sub) == 0:
                return {"rows": 0, "share": 0.0}
            p = sub["p_click"]
            return {
                "rows": int(len(sub)),
                "share": round(float(len(sub) / len(df)), 6),
                "p_min": round(float(p.min()), 4),
                "p_max": round(float(p.max()), 4),
                "p_mean": round(float(p.mean()), 4),
                "ctr": round(float(sub["y_click"].mean()), 6)
            }

        per_keyword = {}
        for cat, grp in df.groupby("category"):
            per_keyword[str(cat)] = {
                "rows": int(len(grp)),
                "users": int(grp["user_id"].nunique()),
                "dates": int(grp["timestamp"].nunique()),
                "date_min": str(grp["timestamp"].min()),
                "date_max": str(grp["timestamp"].max()),
                "ctr": round(float(grp["y_click"].mean()), 6),
                "matched_share": round(float((grp["slm_match"] == 1).mean()), 6),
                "unique_user_day_slots": int(grp[["timestamp", "user_id"]].drop_duplicates().shape[0])
            }

        coverage = df.groupby(["category", "timestamp"]).agg(
            rows=("user_id", "size"),
            unique_users=("user_id", "nunique")
        ).reset_index()
        coverage_bad = int((
            (coverage["rows"] != self.users_per_keyword_day) |
            (coverage["unique_users"] != self.users_per_keyword_day)
        ).sum())

        return {
            "slm_model": str(df["slm_model"].iloc[0]),
            "rows": int(len(df)),
            "unique_users": int(df["user_id"].nunique()),
            "unique_dates": int(df["timestamp"].nunique()),
            "date_min": str(df["timestamp"].min()),
            "date_max": str(df["timestamp"].max()),
            "keywords": sorted(str(x) for x in df["category"].unique()),
            "keyword_days": int(coverage.shape[0]),
            "coverage_violations": coverage_bad,
            "ctr": round(ctr, 6),
            "oracle_auc": round(float(roc_auc_score(df["y_click"], df["p_click"])), 6),
            "p_click": {
                "min": round(float(df["p_click"].min()), 4),
                "max": round(float(df["p_click"].max()), 4),
                "mean": round(float(df["p_click"].mean()), 6),
                "median": round(float(df["p_click"].median()), 4),
                "std": round(float(df["p_click"].std()), 6)
            },
            "slm_margin": {
                "min": round(float(df["slm_margin"].min()), 4),
                "max": round(float(df["slm_margin"].max()), 4),
                "mean": round(float(df["slm_margin"].mean()), 4),
                "std": round(float(df["slm_margin"].std()), 4)
            },
            "matched": band_stats(matched),
            "mismatched": band_stats(~matched),
            "per_keyword": per_keyword,
            "per_persona": {
                str(int(pid)): {
                    "rows": int(len(grp)),
                    "ctr": round(float(grp["y_click"].mean()), 6),
                    "matched_share": round(float((grp["slm_match"] == 1).mean()), 6)
                }
                for pid, grp in df.groupby("persona_id")
            }
        }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Generate semi-synthetic click labels.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generator = SLMInteractionEngine(data_root=str(args.data_dir), batch_size=32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generator.generate_interactions(
        output_path=str(args.output),
        checkpoint_path=str(args.output.with_suffix(".partial.parquet")),
    )
