from pathlib import Path

import pandas as pd


# 여성복과 남성복 루트는 포함하되, 비패션 항목이 섞일 수 있는 Other는 제외합니다.
FASHION_ROOTS = {"Women", "Men"}

# Kids 루트에서 실제 확인한 의류·신발·패션 액세서리 하위 분류만 포함합니다.
KIDS_CLOTHING_GROUPS = {
	"Boys (4+)",
	"Boys 0-24 Mos",
	"Boys 2T-5T",
	"Girls (4+)",
	"Girls 0-24 Mos",
	"Girls 2T-5T",
}
KIDS_FASHION_ITEMS = {
	"Accessories",
	"Bottoms",
	"Coats & Jackets",
	"Dresses",
	"Jeans",
	"One-Pieces",
	"Shoes",
	"Swimwear",
	"Top & T-shirts",
	"Tops & T-Shirts",
}

# 이 루트의 해당 그룹은 원본 카테고리 목록에서 패션 상품으로 확인했습니다.
FASHION_GROUPS_BY_ROOT = {
	"Handmade": {"Bags and Purses", "Clothing", "Jewelry"},
	"Sports & Outdoors": {"Apparel", "Footwear"},
	"Vintage & Collectibles": {"Bags and Purses", "Clothing", "Jewelry"},
}

# Accessories 그룹에는 키링 등 비패션 상품도 있어 실제 leaf를 따로 지정합니다.
HANDMADE_FASHION_ACCESSORIES = {
	"Belt",
	"Eyewear",
	"Gloves",
	"Hair",
	"Hat",
	"Leg Warmers",
	"Necktie",
	"Scarf",
	"Wallet",
	"Watch",
}
VINTAGE_FASHION_ACCESSORIES = {
	"Belt",
	"Brooch",
	"Buckle",
	"Cuff Links",
	"Eyewear",
	"Gloves",
	"Handkerchief",
	"Hat",
	"Necktie",
	"Scarf",
	"Shoes",
	"Wallet",
}
HANDMADE_CHILDREN_FASHION_ITEMS = {"Accessories", "Clothing", "Jewelry"}


def select_fashion_categories(data):
	"""실제 데이터에 존재하는 category_name 중 패션 상품만 선택합니다."""
	# 카테고리를 root, group, leaf 세 단계로 나누어 정해 둔 기준과 비교합니다.
	category_parts = data["category_name"].str.split("/", n=2, expand=True)
	root = category_parts[0]
	group = category_parts[1]
	leaf = category_parts[2]

	# Women과 Men은 전체 루트를, 나머지는 지정한 하위 분류만 포함합니다.
	fashion_mask = root.isin(FASHION_ROOTS) & group.ne("Other")
	fashion_mask |= (
		root.eq("Kids")
		& group.isin(KIDS_CLOTHING_GROUPS)
		& leaf.isin(KIDS_FASHION_ITEMS)
	)

	for category_root, groups in FASHION_GROUPS_BY_ROOT.items():
		fashion_mask |= root.eq(category_root) & group.isin(groups)

	fashion_mask |= (
		root.eq("Handmade")
		& group.eq("Accessories")
		& leaf.isin(HANDMADE_FASHION_ACCESSORIES)
	)
	fashion_mask |= (
		root.eq("Handmade")
		& group.eq("Children")
		& leaf.isin(HANDMADE_CHILDREN_FASHION_ITEMS)
	)
	fashion_mask |= (
		root.eq("Vintage & Collectibles")
		& group.eq("Accessories")
		& leaf.isin(VINTAGE_FASHION_ACCESSORIES)
	)
	# 가방 분류에 실제 존재하는 Diaper Bag은 육아용품이므로 제외합니다.
	fashion_mask &= ~leaf.eq("Diaper Bag")

	return data.loc[data["category_name"].notna() & fashion_mask].copy()


def print_stage_count(stage_name, before_count, after_count):
	"""전처리 단계의 남은 행 수와 제거된 행 수를 출력합니다."""
	removed_count = before_count - after_count
	print(
		f"{stage_name}: {after_count:,}건 유지, "
		f"{removed_count:,}건 제거"
	)


def main():
	# 원본 파일은 읽기만 하고, 결과는 별도의 CSV 파일에 저장합니다.
	project_dir = Path(__file__).parent
	source_path = project_dir / "train.tsv"
	output_path = project_dir / "cleaned_data.csv"
	data = pd.read_csv(source_path, sep="\t")
	print(f"원본 데이터: {len(data):,}건")

	# 확인한 패션 분류 기준에 따라 실제 데이터의 카테고리를 선택합니다.
	before_count = len(data)
	fashion_data = select_fashion_categories(data)
	print_stage_count("패션 카테고리 선택", before_count, len(fashion_data))

	# 실제로 선택된 전체 카테고리 경로와 각 경로의 데이터 개수를 출력합니다.
	print("\n=== 선별된 실제 패션 카테고리별 데이터 개수 ===")
	print(fashion_data["category_name"].value_counts().sort_index().to_string())

	# shipping 값이 1이면 판매자가 배송비를 부담한 상품입니다.
	before_count = len(fashion_data)
	seller_shipping_data = fashion_data.loc[
		fashion_data["shipping"].eq(1)
	].copy()
	print_stage_count(
		"판매자 배송비 부담 상품 선택", before_count, len(seller_shipping_data)
	)

	# 가격이 0 이하인 행만 제거하며, 고가 상품은 별도로 제거하지 않습니다.
	before_count = len(seller_shipping_data)
	positive_price_data = seller_shipping_data.loc[
		seller_shipping_data["price"] > 0
	].copy()
	print_stage_count("가격 0 이하 상품 제거", before_count, len(positive_price_data))

	# 브랜드가 비어 있으면 Unknown, 설명 누락이나 기본 문구는 No description으로 통일합니다.
	positive_price_data["brand_name"] = positive_price_data["brand_name"].fillna(
		"Unknown"
	)
	positive_price_data["item_description"] = positive_price_data[
		"item_description"
	].fillna("No description")
	positive_price_data["item_description"] = positive_price_data[
		"item_description"
	].replace("No description yet", "No description")

	# 모델 입력에 필요하지 않은 식별자와 배송비 컬럼을 제거합니다.
	cleaned_data = positive_price_data.drop(columns=["train_id", "shipping"])

	print("\n=== 최종 데이터 요약 ===")
	print(f"최종 데이터 개수: {len(cleaned_data):,}건")

	print("\n컬럼별 결측치 개수:")
	print(cleaned_data.isna().sum().to_string())

	print("\n가격 통계:")
	print(
		cleaned_data["price"]
		.agg(["mean", "median", "min", "max"])
		.rename(
			index={
				"mean": "평균",
				"median": "중앙값",
				"min": "최솟값",
				"max": "최댓값",
			}
		)
	)

	print("\n상품 상태별 데이터 개수:")
	print(cleaned_data["item_condition_id"].value_counts().sort_index().to_string())

	print("\n상위 20개 브랜드:")
	print(cleaned_data["brand_name"].value_counts().head(20).to_string())

	# 원본 train.tsv 대신 전처리 결과를 cleaned_data.csv로 저장합니다.
	cleaned_data.to_csv(output_path, index=False)
	print(f"\n전처리 결과 저장 완료: {output_path}")


if __name__ == "__main__":
	main()
