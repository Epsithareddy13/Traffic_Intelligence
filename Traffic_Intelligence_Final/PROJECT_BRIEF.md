# Project Brief

## Title
Vision-Based Intelligent Traffic Analysis and Demand-Responsive Adaptive Signal Optimization Using Deep Learning

## Problem statement
Urban traffic analysis requires reliable vehicle detection, tracking and traffic-demand estimation. Manual video review is time-consuming, while fixed-time signal plans cannot respond to changing demand. This project develops a computer-vision pipeline for recorded traffic datasets and evaluates a demand-responsive signal allocation policy in a controlled queue simulation.

## Objectives
- Detect and classify common road vehicles in recorded traffic video.
- Track vehicles across frames and derive sequence-level traffic indicators.
- Estimate aggregate vehicle arrival demand from observed tracks.
- Compare fixed-time and demand-responsive signal allocation under documented simulation assumptions.
- Produce reproducible CSV/JSON experiment outputs and annotated video evidence.

## Scope
The application is offline and dataset-driven. It requires no CCTV, live camera, or road infrastructure access. It is a research prototype, not a certified traffic signal controller.

## Research contribution to investigate
Evaluate whether video-derived traffic-demand estimates can inform a queue-aware signal allocation policy that improves queue and delay metrics over a fixed-time baseline under controlled, repeatable scenarios. Novelty must be established through literature review and experimental evidence; the use of YOLO/ByteTrack alone is not claimed as novel.
