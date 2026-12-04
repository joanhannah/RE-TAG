from pathlib import Path

import pandas as pd


def main():
	# 이 스크립트와 같은 폴더에 있는 원본 TSV 파일을 탭 구분자로 읽습니다.
	data_path = Path(__file__).with_name("train.tsv")
	data = pd.read_csv(data_path, sep="\t")

	# 데이터의 전체 크기, 컬럼 이름, 앞부분을 확인합니다.
	print("=== 데이터 크기 ===")
	print(f"행 개수: {data.shape[0]:,}")
	print(f"열 개수: {data.shape[1]:,}")

	print("\n=== 전체 컬럼 이름 ===")
	print(data.columns.tolist())

	print("\n=== 처음 5개 데이터 ===")
	print(data.head())

	# 각 컬럼이 어떤 자료형으로 읽혔는지 확인합니다.
	print("\n=== 컬럼별 데이터 타입 ===")
	print(data.dtypes)

	# 결측치 개수와 전체 행에서 차지하는 비율을 함께 계산합니다.
	print("\n=== 컬럼별 결측치 개수와 비율 ===")
	missing_count = data.isna().sum()
	missing_summary = pd.DataFrame(
		{
			"결측치 개수": missing_count,
			"결측치 비율(%)": (missing_count / len(data) * 100).round(2),
		}
	)
	print(missing_summary)

	# 판매 가격은 결측값을 제외한 평균, 중앙값, 최솟값, 최댓값을 출력합니다.
	print("\n=== 판매 가격 통계 ===")
	print(data["price"].agg(["mean", "median", "min", "max"]).rename(index={
		"mean": "평균",
		"median": "중앙값",
		"min": "최솟값",
		"max": "최댓값",
	}))

	# 상품 상태별 행 개수를 확인합니다. 값이 없는 행도 별도로 셉니다.
	print("\n=== 상품 상태별 데이터 개수 ===")
	print(data["item_condition_id"].value_counts(dropna=False).sort_index())

	# 카테고리 문자열의 첫 부분은 상위 분류, 두 번째 부분은 하위 분류입니다.
	categories = data["category_name"].fillna("(결측)").str.split("/")
	category_summary = pd.DataFrame(
		{
			"상위 분류": categories.str[0],
			"하위 분류": categories.str[1].fillna("(하위 분류 없음)"),
		}
	)
	print("\n=== 상위 분류별 데이터 개수 ===")
	print(category_summary["상위 분류"].value_counts(dropna=False))

	print("\n=== 상위·하위 분류별 데이터 개수 ===")
	print(
		category_summary.value_counts(
			["상위 분류", "하위 분류"], dropna=False
		).sort_index()
	)

	# 브랜드가 비어 있는 항목은 제외하고 판매 등록 수 상위 20개를 출력합니다.
	print("\n=== 거래량 상위 20개 브랜드 ===")
	print(data["brand_name"].value_counts().head(20))

	# Mercari 데이터에서 shipping 0은 구매자, 1은 판매자가 배송비를 부담합니다.
	shipping_payer = data["shipping"].map(
		{0: "구매자 부담 (shipping=0)", 1: "판매자 부담 (shipping=1)"}
	)
	shipping_payer = shipping_payer.fillna(
		"알 수 없는 값 (" + data["shipping"].astype("string") + ")"
	)
	print("\n=== 배송비 부담 주체별 데이터 개수 ===")
	print(shipping_payer.value_counts(dropna=False).sort_index())


if __name__ == "__main__":
	main()
