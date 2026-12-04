from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).parent
DATA_PATH = PROJECT_DIR / "cleaned_data.csv"
FIGURES_DIR = PROJECT_DIR / "figures"
MAIN_COLOR = "#287D78"


def save_figure(figure, filename):
	"""그림을 흰색 배경의 고해상도 PNG로 저장하고 닫습니다."""
	output_path = FIGURES_DIR / filename
	figure.savefig(
		output_path,
		dpi=300,
		bbox_inches="tight",
		facecolor="white",
	)
	plt.close(figure)
	print(f"그래프 저장 완료: {output_path}")


def print_statistics(data, category_counts, condition_counts, brand_counts,
					 condition_prices, category_prices, price_99):
	"""시각화에 사용한 주요 통계를 터미널에 출력합니다."""
	print("=== 데이터 요약 ===")
	print(f"행 개수: {len(data):,}")
	print(f"열 개수: {len(data.columns):,}")

	print("\n=== 판매 가격 통계 (USD) ===")
	print(data["price"].agg(["mean", "median", "min", "max"]).rename(index={
		"mean": "평균",
		"median": "중앙값",
		"min": "최솟값",
		"max": "최댓값",
	}).round(2))
	print(f"상위 1% 확대 기준 가격 (99th percentile): ${price_99:,.2f}")

	print("\n=== 상품 상태별 데이터 개수 ===")
	print(condition_counts.to_string())

	print("\n=== 상품 상태별 평균 판매 가격 (USD) ===")
	print(condition_prices.round(2).to_string())

	print("\n=== 데이터 개수 기준 상위 15개 브랜드 (Unknown 제외) ===")
	print(brand_counts.to_string())

	print("\n=== 최상위 카테고리별 상품 개수와 비율 ===")
	category_summary = pd.DataFrame(
		{
			"상품 개수": category_counts,
			"비율(%)": (category_counts / len(data) * 100).round(2),
		}
	)
	print(category_summary.to_string())

	print("\n=== 최상위 카테고리별 평균 판매 가격 (USD) ===")
	print(category_prices.round(2).to_string())


def main():
	# 프로젝트 폴더의 전처리 결과를 읽고, 그래프 저장 폴더를 준비합니다.
	if not DATA_PATH.exists():
		raise FileNotFoundError(
			f"{DATA_PATH} 파일이 없습니다. 먼저 preprocess.py를 실행해 주세요."
		)
	data = pd.read_csv(DATA_PATH)
	required_columns = {
		"price",
		"item_condition_id",
		"brand_name",
		"category_name",
	}
	missing_columns = required_columns - set(data.columns)
	if missing_columns:
		raise ValueError(f"CSV에 필요한 컬럼이 없습니다: {sorted(missing_columns)}")
	FIGURES_DIR.mkdir(exist_ok=True)

	# 흰색 배경과 통일된 청록색 계열을 모든 그래프에 적용합니다.
	sns.set_theme(
		style="whitegrid",
		context="notebook",
		rc={
			"axes.facecolor": "white",
			"figure.facecolor": "white",
			"axes.edgecolor": "#D9E1E0",
			"grid.color": "#E7ECEB",
			"axes.titleweight": "bold",
			"axes.labelcolor": "#263736",
			"text.color": "#263736",
		},
	)

	# 카테고리 이름의 첫 단계가 실제 데이터의 최상위 분류입니다.
	# 별도 Series로 만들어 CSV에서 읽은 DataFrame의 컬럼은 변경하지 않습니다.
	top_category = data["category_name"].str.split("/", n=1).str[0]
	price_99 = data["price"].quantile(0.99)
	condition_order = [1, 2, 3, 4, 5]
	condition_counts = data["item_condition_id"].value_counts().reindex(
		condition_order, fill_value=0
	)
	condition_prices = data.groupby("item_condition_id")["price"].mean().reindex(
		condition_order
	)
	brand_counts = (
		data.loc[data["brand_name"].ne("Unknown"), "brand_name"]
		.value_counts()
		.head(15)
	)
	category_counts = top_category.value_counts()
	category_prices = data.groupby(top_category)["price"].mean().sort_values(
		ascending=False
	)

	print_statistics(
		data,
		category_counts,
		condition_counts,
		brand_counts,
		condition_prices,
		category_prices,
		price_99,
	)

	# 1. 전체 가격 범위와 상위 1% 가격을 제외한 확대 범위를 함께 그립니다.
	# 확대용 Series만 따로 선택하며 원본 데이터의 가격 값은 수정하지 않습니다.
	zoomed_prices = data.loc[data["price"] <= price_99, "price"]
	figure, axes = plt.subplots(1, 2, figsize=(14, 5))
	sns.histplot(data=data, x="price", bins=60, color=MAIN_COLOR, ax=axes[0])
	axes[0].set_title("Sale Price Distribution: Full Range")
	axes[0].set_xlabel("Sale Price (USD)")
	axes[0].set_ylabel("Number of Listings")
	sns.histplot(x=zoomed_prices, bins=60, color=MAIN_COLOR, ax=axes[1])
	axes[1].set_xlim(0, price_99)
	axes[1].set_title("Sale Price Distribution: Up to 99th Percentile")
	axes[1].set_xlabel("Sale Price (USD)")
	axes[1].set_ylabel("Number of Listings")
	figure.tight_layout()
	save_figure(figure, "01_price_distribution.png")

	# 2. 상품 상태 1~5별 상품 개수를 막대그래프로 표시합니다.
	condition_plot_data = condition_counts.rename_axis("Item Condition").reset_index(
		name="Number of Listings"
	)
	figure, axis = plt.subplots(figsize=(8, 5))
	sns.barplot(
		data=condition_plot_data,
		x="Item Condition",
		y="Number of Listings",
		color=MAIN_COLOR,
		ax=axis,
	)
	axis.set_title("Listings by Item Condition")
	axis.set_xlabel("Item Condition (1-5)")
	axis.set_ylabel("Number of Listings")
	figure.tight_layout()
	save_figure(figure, "02_condition_counts.png")

	# 3. Unknown 브랜드를 제외한 상품 수 상위 15개를 가로 막대그래프로 그립니다.
	brand_plot_data = brand_counts.sort_values(ascending=True).rename_axis(
		"Brand"
	).reset_index(name="Number of Listings")
	figure, axis = plt.subplots(figsize=(10, 7))
	sns.barplot(
		data=brand_plot_data,
		x="Number of Listings",
		y="Brand",
		color=MAIN_COLOR,
		ax=axis,
	)
	axis.set_title("Top 15 Brands by Number of Listings")
	axis.set_xlabel("Number of Listings")
	axis.set_ylabel("Brand")
	figure.tight_layout()
	save_figure(figure, "03_top_15_brands.png")

	# 4. 상품 상태별 평균 판매 가격을 비교합니다.
	condition_price_data = condition_prices.rename_axis("Item Condition").reset_index(
		name="Average Sale Price (USD)"
	)
	figure, axis = plt.subplots(figsize=(8, 5))
	sns.barplot(
		data=condition_price_data,
		x="Item Condition",
		y="Average Sale Price (USD)",
		color=MAIN_COLOR,
		ax=axis,
	)
	axis.set_title("Average Sale Price by Item Condition")
	axis.set_xlabel("Item Condition (1-5)")
	axis.set_ylabel("Average Sale Price (USD)")
	figure.tight_layout()
	save_figure(figure, "04_average_price_by_condition.png")

	# 5. 실제 최상위 카테고리별 상품 비율을 도넛 차트로 표시합니다.
	category_palette = sns.color_palette("crest", n_colors=len(category_counts))
	figure, axis = plt.subplots(figsize=(11, 7))
	axis.pie(
		category_counts,
		autopct=lambda percentage: f"{percentage:.1f}%" if percentage >= 3 else "",
		startangle=90,
		counterclock=False,
		colors=category_palette,
		wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
		pctdistance=0.78,
		textprops={"fontsize": 9},
	)
	axis.set_title("Listing Share by Top-Level Category")
	axis.set_aspect("equal")
	category_percentages = category_counts / category_counts.sum() * 100
	legend_labels = [
		f"{category} ({percentage:.1f}%)"
		for category, percentage in category_percentages.items()
	]
	axis.legend(
		legend_labels,
		loc="center left",
		bbox_to_anchor=(1, 0.5),
		frameon=False,
	)
	figure.tight_layout()
	save_figure(figure, "05_top_category_share.png")

	# 6. 최상위 카테고리별 평균 판매 가격을 비교합니다.
	category_price_data = category_prices.sort_values(ascending=True).rename_axis(
		"Top-Level Category"
	).reset_index(name="Average Sale Price (USD)")
	figure, axis = plt.subplots(figsize=(10, 6))
	sns.barplot(
		data=category_price_data,
		x="Average Sale Price (USD)",
		y="Top-Level Category",
		color=MAIN_COLOR,
		ax=axis,
	)
	axis.set_title("Average Sale Price by Top-Level Category")
	axis.set_xlabel("Average Sale Price (USD)")
	axis.set_ylabel("Top-Level Category")
	figure.tight_layout()
	save_figure(figure, "06_average_price_by_category.png")

	print(f"\n그래프 저장 폴더: {FIGURES_DIR}")
	print("총 그래프 파일 수: 6개 (각 PNG, 300 DPI)")


if __name__ == "__main__":
	main()
