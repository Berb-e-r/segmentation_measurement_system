"""Gradio demo for the segmentation and measurement system."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

from src.infer import default_weights_path, run_inference_on_array

PROJECT_ROOT = Path(__file__).resolve().parent


def run_demo(
    image,
    model_name: str,
    weights_path: str,
    num_classes: int,
    image_size: int,
    threshold: float,
) -> tuple[object, object, object, pd.DataFrame, str]:
    """Run the Gradio demo callback."""
    if image is None:
        raise gr.Error("Please upload an image first.")

    resolved_weights = None
    if weights_path:
        candidate = Path(weights_path).expanduser()
        resolved_weights = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    result = run_inference_on_array(
        image_rgb=image,
        sample_id="gradio_demo",
        weights_path=resolved_weights,
        model_name=model_name,
        num_classes=int(num_classes),
        image_size=int(image_size),
        threshold=float(threshold),
        device="auto",
        output_root=PROJECT_ROOT / "outputs",
        min_area=10,
        save_outputs=True,
    )

    dataframe = result["dataframe"]
    display_columns = [
        column
        for column in [
            "instance_id",
            "class_id",
            "area",
            "perimeter",
            "major_axis_length",
            "minor_axis_length",
            "aspect_ratio",
            "skeleton_length",
            "bbox_x",
            "bbox_y",
            "bbox_width",
            "bbox_height",
            "centroid_x",
            "centroid_y",
        ]
        if column in dataframe.columns
    ]
    if dataframe.empty:
        dataframe = pd.DataFrame([{"message": "No valid target region was detected."}])
    else:
        dataframe = dataframe[display_columns]

    return image, result["mask_rgb"], result["overlay_rgb"], dataframe, result["metadata"]["note"]


def build_demo() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(title="Segmentation Measurement System") as demo:
        gr.Markdown(
            """
            # 图像分割与目标测量系统
            上传图像后，系统会输出分割结果、叠加可视化图，以及面积/周长/长短轴/外接框等测量指标。
            如果没有训练权重，系统会自动回退到启发式分割，方便先做流程演示。
            """
        )

        with gr.Row():
            input_image = gr.Image(label="输入图像", type="numpy")
            with gr.Column():
                model_name = gr.Dropdown(
                    choices=["unet", "deeplabv3", "deeplabv3plus"],
                    value="unet",
                    label="模型类型",
                )
                weights = gr.Textbox(label="权重路径", value=str(default_weights_path()))
                num_classes = gr.Number(label="类别数", value=1, precision=0)
                image_size = gr.Number(label="输入尺寸", value=512, precision=0)
                threshold = gr.Slider(label="二值阈值", minimum=0.1, maximum=0.9, value=0.5, step=0.05)
                run_button = gr.Button("开始推理", variant="primary")

        with gr.Row():
            original_out = gr.Image(label="原图", type="numpy")
            mask_out = gr.Image(label="分割掩膜", type="numpy")
            overlay_out = gr.Image(label="结果叠加图", type="numpy")

        table_out = gr.Dataframe(label="测量结果表", wrap=True)
        note_out = gr.Textbox(label="运行说明", interactive=False)

        run_button.click(
            fn=run_demo,
            inputs=[input_image, model_name, weights, num_classes, image_size, threshold],
            outputs=[original_out, mask_out, overlay_out, table_out, note_out],
        )

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False)
