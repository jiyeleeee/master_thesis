import json
import os

def remove_answers_and_save_perfectly(input_file):
    try:
        # 1. 파일 경로 및 이름 분리
        directory, filename = os.path.split(input_file)
        
        # 2. 새로운 디렉토리(폴더) 경로 설정
        output_dir = "AMC23_remove answers from result"
        
        # 폴더가 없으면 생성 (있으면 넘어감)
        os.makedirs(output_dir, exist_ok=True)
        
        # 3. 최종 출력 파일 경로 설정
        output_file = os.path.join(output_dir, filename)

        # 4. JSON 파일 읽기
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 잘라낼 기준 문구들 (순서는 상관없음, 위치가 중요함)
        separators = [
            "**Final Answer**",
            "The answer is",
            "the answer is",
            "Therefore, the answer is",
            "Therefore, unique solution is",
            "Therefore, I can be confident",
            "Therefore, I feel confident",
            "the answer should be",
            "Hence, the answer is",
            "Thus, the answer is",
            #"i think the answer is"
            "Final Answer"
        ]

        count = 0
        if "detailed_results" in data:
            for item in data["detailed_results"]:
                if "thinking_content" in item:
                    content = item["thinking_content"]
                    
                    # --- 핵심 수정 로직 시작 ---
                    # 텍스트 내에 존재하는 모든 구분자의 시작 위치를 찾습니다.
                    found_indices = []
                    for sep in separators:
                        index = content.find(sep)
                        if index != -1:
                            found_indices.append(index)
                    
                    # 찾은 위치가 하나라도 있다면
                    if found_indices:
                        # 가장 작은 인덱스(가장 먼저 등장한 구분자)를 찾습니다.
                        cutoff_index = min(found_indices)
                        
                        # 그 위치 앞까지만 잘라냅니다.
                        item["thinking_content"] = content[:cutoff_index].strip()
                        count += 1
                    # --- 핵심 수정 로직 끝 ---
                    
                    else:
                        # 구분자가 아예 없는 경우 안전장치 (\boxed 제거)
                        lines = content.split('\n')
                        if lines and "\\boxed" in lines[-1]:
                            item["thinking_content"] = "\n".join(lines[:-1]).strip()
                            count += 1

        # 결과 저장
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            
        print(f"✅ 완벽하게 처리되었습니다! 총 {count}개의 항목이 수정되었습니다.")
        print(f"📂 저장 폴더: {output_dir}")
        print(f"📄 저장 파일: {output_file}")

    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {input_file}")
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {e}")

# --- 실행 설정 ---
#target_file = '/home/jiyelee/master_thesis/evaluation_results_amc23_5/amc23_results_think_Qwen_Qwen3-32B_20251214_180434.json'
target_file = 'evaluation_results_amc23_5/amc23_results_think_Qwen_Qwen3-14B_20251212_234333.json'
remove_answers_and_save_perfectly(target_file)