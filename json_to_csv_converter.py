import json
import pandas as pd

def extract_dataset(json_file_path: str) -> pd.DataFrame:
    """
    Extracts relevant information from a JSON file (based on a specific schema)
    and converts it into a Pandas DataFrame suitable for machine learning tasks.

    Args:
        json_file_path: Path to the input JSON file.

    Returns:
        A Pandas DataFrame containing the extracted data.
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found at {json_file_path}")
        return pd.DataFrame()
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {json_file_path}")
        return pd.DataFrame()
    except Exception as e:
        print(f"An unexpected error occurred while reading the file: {e}")
        return pd.DataFrame()

    all_rows_data = []

    # Define the metadata schema names and classification values to extract,
    # based on the user's example.
    TARGET_METADATA_SCHEMAS = [
        "systemId", "eventUuid", "startTime", "endTime", "type",
        "typeSource", "weightDelta", "grossWeight", "numFaces", "avgConfidence"
    ]
    TARGET_CLASSIFICATION_VALUES = [
        "FOOD_WASTE_VISIBILITY", "EVENT_ACTION_COMMENCING",
        "FACE_IDENTITY_MASKED", "EVENT_TYPE"
    ]

    for record_index, record in enumerate(data):
        row_dict = {}

        # 1. data_row fields
        data_row = record.get('data_row', {})
        row_dict['data_row/id'] = data_row.get('id')
        row_dict['data_row/global_key'] = data_row.get('global_key')
        row_dict['data_row/row_data'] = data_row.get('row_data')

        # 2. data_row.details fields
        details = data_row.get('details', {})
        row_dict['data_row/details/dataset_id'] = details.get('dataset_id')
        row_dict['data_row/details/updated_at'] = details.get('updated_at')

        # 3. media_attributes fields
        media_attributes = record.get('media_attributes', {})
        row_dict['media_attributes/frame_count'] = media_attributes.get('frame_count')

        # 4. metadata_fields
        metadata_fields = record.get('metadata_fields', [])
        metadata_map = {mf.get('schema_name'): mf.get('value') 
                        for mf in metadata_fields if mf.get('schema_name')}
        for schema_name in TARGET_METADATA_SCHEMAS:
            row_dict[f'metadata_fields/{schema_name}'] = metadata_map.get(schema_name)

        # 5. projects and classifications
        projects_data = record.get('projects', {})
        project_name_found = False
        classifications_found = False

        if projects_data:
            first_project_key = next(iter(projects_data), None)
            if first_project_key:
                project_content = projects_data[first_project_key]
                row_dict['projects/name'] = project_content.get('name')
                project_name_found = True

                labels = project_content.get('labels', [])
                if labels and isinstance(labels, list) and len(labels) > 0:
                    annotations = labels[0].get('annotations', {})
                    classifications = annotations.get('classifications', [])
                    
                    classification_answers_map = {}
                    for cf in classifications:
                        q_value = cf.get('value') # Question identifier
                        answer = None
                        if cf.get('radio_answer'):
                            answer = cf['radio_answer'].get('value')
                            if answer is None: # Fallback to name if value is not present
                                answer = cf['radio_answer'].get('name')
                        elif cf.get('checklist_answers'):
                            ans_list = []
                            for chk_ans in cf['checklist_answers']:
                                chk_val = chk_ans.get('value')
                                if chk_val is None: # Fallback to name
                                    chk_val = chk_ans.get('name')
                                if chk_val is not None:
                                    ans_list.append(str(chk_val))
                            if ans_list:
                                answer = "|".join(ans_list)
                        
                        if q_value and answer is not None:
                            classification_answers_map[q_value] = answer
                    
                    for class_val_name in TARGET_CLASSIFICATION_VALUES:
                        row_dict[f'projects/classifications/{class_val_name}'] = classification_answers_map.get(class_val_name)
                    classifications_found = True
        
        if not project_name_found:
            row_dict['projects/name'] = None
        if not classifications_found:
            for class_val_name in TARGET_CLASSIFICATION_VALUES:
                row_dict[f'projects/classifications/{class_val_name}'] = None
        
        all_rows_data.append(row_dict)

    df = pd.DataFrame(all_rows_data)
    return df

# Example of how to use the function:
# if __name__ == '__main__':
#     # Create a dummy 'input.json' file with the content provided by the user
#     # for testing purposes.
#     dummy_json_data = [
#   {
#     "data_row": {
#       "id": "cmb0f1azh83be07966bchaseh",
#       "global_key": "bc16033e-fba2-4982-8fe9-1c81234d86f4",
#       "row_data": "https://e5251f96e0164a19b3cd12c7a0b3174a.s3.us-east-1.amazonaws.com/mufin_videos/systemId=4296e0cd-ab2c-4721-a670-6e1345815a1f_eventUuid=bc16033e-fba2-4982-8fe9-1c81234d86f4.mp4",
#       "details": {
#         "dataset_id": "cm5wc01o500e50722s3jz5scs",
#         "dataset_name": "Mufin Datasets",
#         "created_at": "2025-05-23T06:24:31.416+00:00",
#         "updated_at": "2025-05-23T06:24:49.149+00:00",
#         "last_activity_at": "2025-06-09T10:08:52.911+00:00",
#         "created_by": "phong.dinhvo@winnowsolutions.com"
#       }
#     },
#     "media_attributes": {
#       "height": 480,
#       "width": 640,
#       "asset_type": "video",
#       "mime_type": "video/mp4",
#       "frame_rate": 1,
#       "frame_count": 187
#     },
#     "metadata_fields": [
#       {"schema_id": "cmaxp0apm0a5107vz0yd5av7m", "schema_name": "systemId", "schema_kind": "CustomMetadataString", "value": "4296e0cd-ab2c-4721-a670-6e1345815a1f"},
#       {"schema_id": "cmaxp0b3t04xr070ugv2k8wyb", "schema_name": "eventUuid", "schema_kind": "CustomMetadataString", "value": "bc16033e-fba2-4982-8fe9-1c81234d86f4"},
#       {"schema_id": "cmaxp0bhl08b207ztb8dp1ew9", "schema_name": "startTime", "schema_kind": "CustomMetadataString", "value": "2025-05-16T04:24:51.728770331Z"},
#       {"schema_id": "cmaxp0c8h0b5p0716gwq41tl3", "schema_name": "endTime", "schema_kind": "CustomMetadataString", "value": "2025-05-16T04:25:10.446704432Z"},
#       {"schema_id": "cmaxp0cnu09te07wcgb7y3cp3", "schema_name": "type", "schema_kind": "CustomMetadataString", "value": "BIN_PLACED"},
#       {"schema_id": "cmaxp0d2j046m07wtcgrk8y0c", "schema_name": "typeSource", "schema_kind": "CustomMetadataString", "value": "USER"},
#       {"schema_id": "cmaxp0dga05in07zh829f812c", "schema_name": "weightDelta", "schema_kind": "CustomMetadataNumber", "value": 2660.0},
#       {"schema_id": "cmaxp0dud0ciu07zbhr6q9lpg", "schema_name": "grossWeight", "schema_kind": "CustomMetadataNumber", "value": 2600.0},
#       {"schema_id": "cmb0dl2ci0hql071t7mkvdsoc", "schema_name": "numFaces", "schema_kind": "CustomMetadataNumber", "value": 15.0},
#       {"schema_id": "cmb0dl2qt05b207369b4jdr7n", "schema_name": "avgConfidence", "schema_kind": "CustomMetadataNumber", "value": 98.2667978922526}
#     ],
#     "projects": {
#       "cmbhxm0p50pix07ybfyj2elqw": {
#         "name": "MufinVideoV0",
#         "labels": [
#           {
#             "label_kind": "Video", "version": "1.0.0", "id": "cmbox98ij0bal07fl1mgs06ja",
#             "annotations": {
#               "frames": {}, "segments": {}, "key_frame_feature_map": {},
#               "classifications": [
#                 {"feature_id": "cmbox99y809hk07h8gutq470s", "feature_schema_id": "cmbhyk1sk068r07wa9ru5bulz", "name": "If the action is scale waste added...", "value": "FOOD_WASTE_VISIBILITY", "radio_answer": {"feature_id": "cmbox99y809ho07h8amev1807", "feature_schema_id": "cmbj7jh2b08bo07wnhnkrgwaf", "name": "No", "value": "NO"}},
#                 {"feature_id": "cmbox99y809hl07h851gg5a80", "feature_schema_id": "cmbhyk1sl068v07wa4guw8d2c", "name": "When did the action commence...", "value": "EVENT_ACTION_COMMENCING", "radio_answer": {"feature_id": "cmbox99y809hp07h83ttw1ulz", "feature_schema_id": "cmbhyk1sl068w07wa7z6gh466", "name": "Early in video", "value": "EARLY"}},
#                 {"feature_id": "cmbox99y809hm07h865sx88yh", "feature_schema_id": "cmbhyk1sm069507wa4vaaf9ql", "name": "Face blurring hides personal identity...", "value": "FACE_IDENTITY_MASKED", "radio_answer": {"feature_id": "cmbox99y809hq07h8hd8r0ngd", "feature_schema_id": "cmbj7jh2d08bw07wnawljhaed", "name": "No (some faces are exposed)", "value": "NO"}},
#                 {"feature_id": "cmbox99y809hn07h8abb8fese", "feature_schema_id": "cmbhyk1si068d07wa37aa7z4t", "name": "What action(s) was performed...", "value": "EVENT_TYPE", "checklist_answers": [{"feature_id": "cmboxbomu00052v6s001rgoof", "feature_schema_id": "cmbhyk1sj068i07wa2dkoapsu", "name": "Bin placed", "value": "BIN_PLACED"}]}
#               ]
#             }
#           }
#         ]
#       }
#     }
#   }
# ]
#     # input_file = 'input.json'
#     # with open(input_file, 'w', encoding='utf-8') as f:
#     #     json.dump(dummy_json_data, f, indent=2)
#     #
#     # print(f"Attempting to extract data from {input_file}")
#     # df = extract_dataset(input_file)
#     #
#     # if not df.empty:
#     #     print("\nSuccessfully extracted DataFrame:")
#     #     print(df.head())
#     #     print("\nDataFrame Info:")
#     #     df.info()
#     # else:
#     #     print("\nDataFrame is empty, check for errors above.")
