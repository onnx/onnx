<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# Metadata

In addition to the core metadata recommendations listed in the [extensibility documentation](IR.md#optional-metadata) there is additional experimental metadata to help provide information for model inputs and outputs.

This metadata applies to all input and output tensors of a given category.  The first such category we define is: `Image`.

## Motivation

The motivation of such a mechanism is to allow model authors to convey to model consumers enough information for them to consume the model.

In the case of images there are many option for providing valid image data.  However a model which consumes images was trained with a particular set of these options which must
be used during inferencing.

The goal is this proposal is to provide enough metadata that the model consumer can perform their own featurization prior to running the model and provide a compatible input or retrieve an output and know what its format is.

## Image Category Definition

For every tensor in this model that uses [Type Denotation](TypeDenotation.md) to declare itself an `IMAGE`, you SHOULD provide metadata to assist the model consumer.  Note that any metadata provided using this mechanism is global to ALL types
with the accompanying denotation.

Keys and values are case insensitive.

Specifically, we define here the following set image metadata:

|Key|Value|Description|
|-----|----|-----------|
|`Image.BitmapPixelFormat`|__string__|Specifies the format of pixel data. Each enumeration value defines a channel ordering and bit depth. Possible values: <ul><li>`Gray8`: 1 channel image, the pixel data is 8 bpp grayscale.</li><li>`Rgb8`: 3 channel image, channel order is RGB, pixel data is 8bpp (No alpha)</li><li>`Bgr8`: 3 channel image, channel order is BGR, pixel data is 8bpp (No alpha)</li><li>`Rgba8`: 4 channel image, channel order is RGBA, pixel data is 8bpp (Straight alpha)</li><li>`Bgra8`: 4 channel image, channel order is BGRA, pixel data is 8bpp (Straight alpha)</li></ul>|
|`Image.ColorSpaceGamma`|__string__|Specifies the gamma color space used. Possible values:<ul><li>`Linear`: Linear color space, gamma == 1.0</li><li>`SRGB`: sRGB color space, gamma == 2.2</li></ul>|
|`Image.NominalPixelRange`|__string__|Specifies the range that pixel values are stored. Possible values: <ul><li>`NominalRange_0_255`:  [0...255] for 8bpp samples</li><li>`Normalized_0_1`: [0...1] pixel data is stored normalized</li><li>`Normalized_1_1`: [-1...1] pixel data is stored normalized</li><li>`NominalRange_16_235`: [16...235] for 8bpp samples</li></ul>|

## Model lineage

A model file often passes through several tools: an exporter, then for example a quantizer, an optimizer and a compiler. `producer_name` and `producer_version` hold only one of them. The `onnx.lineage` property is a convention for recording all of them, so that runtimes, model hubs, SBOM generators and auditors can tell how a file was made. It is optional, and tools that do not use it are unaffected.

The value of `onnx.lineage` in `ModelProto.metadata_props` is a JSON array of objects, one per tool, oldest first. A tool that writes a model should append its own entry and keep the existing ones, without rewriting or removing earlier entries.

```json
[
  {"tool": "example-exporter", "version": "2.1.0", "action": "export"},
  {"tool": "example-quantizer", "version": "1.4.0", "action": "quantize", "details": {"format": "QDQ", "bits": 4}},
  {"tool": "onnx.version_converter", "version": "1.24.0", "action": "convert", "details": {"target_opset": 21}}
]
```

|Field|Required|Value|Description|
|-----|--------|-----|-----------|
|`tool`|yes|non-empty string|The name of the tool.|
|`version`|yes|non-empty string|The version of the tool.|
|`action`|yes|non-empty string|What the tool did. Suggested values: `export`, `convert`, `optimize`, `quantize`, `compile`, `edit`, `package`.|
|`timestamp`|no|string|The time of processing, preferably ISO 8601 in UTC. Omit it when the output should be reproducible.|
|`details`|no|JSON object|Tool-defined information, such as the options used.|
|`input_sha256`|no|string|The SHA-256 digest of the input model file as 64 lowercase hexadecimal digits, to link a file to the one it was made from.|

Consumers should ignore fields they do not know. The value should be strict JSON: `NaN` and `Infinity` are not JSON.

`producer_name` and `producer_version` name the tool that wrote the file, which is normally the tool of the last lineage entry. Tools should set them to themselves rather than clear them; earlier tools remain in the lineage.

Entries should not contain local file paths, user names, host names or other personal data.

`onnx.checker` does not validate this property, and a consumer that cannot parse the value should ignore it: the lineage is informational and does not affect how a model is loaded or run.

In Python, use `onnx.helper.append_model_lineage` to add an entry and `onnx.helper.get_model_lineage` to read the lineage. Both raise `ValueError` if the existing value does not follow this format.
