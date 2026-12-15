from __future__ import annotations

import base64
import io
import pathlib
from datetime import date, datetime
from typing import Any, Iterable, Mapping, NamedTuple, TypeVar, cast

import anyio
import pydantic
from typing_extensions import Literal, get_args, override
from typing_extensions import get_type_hints as _get_type_hints

from .._compat import get_origin, is_typeddict, model_dump
from .._files import is_base64_file_input
from ._typing import (
    extract_type_arg,
    is_annotated_type,
    is_iterable_type,
    is_list_type,
    is_required_type,
    is_union_type,
    strip_annotated_type,
)
from ._utils import (
    is_given,
    is_iterable,
    is_list,
    is_mapping,
    lru_cache,
)

_T = TypeVar("_T")


# TODO: support for drilling globals() and locals()
# TODO: ensure works correctly with forward references in all cases


PropertyFormat = Literal["iso8601", "base64", "custom"]


class PropertyInfo:
    """Metadata class to be used in Annotated types to provide information about a given type.

    For example:

    class MyParams(TypedDict):
        account_holder_name: Annotated[str, PropertyInfo(alias='accountHolderName')]

    This means that {'account_holder_name': 'Robert'} will be transformed to
    {'accountHolderName': 'Robert'} before being sent to the API.
    """

    alias: str | None
    format: PropertyFormat | None
    format_template: str | None
    discriminator: str | None

    def __init__(
        self,
        *,
        alias: str | None = None,
        format: PropertyFormat | None = None,
        format_template: str | None = None,
        discriminator: str | None = None,
    ) -> None:
        self.alias = alias
        self.format = format
        self.format_template = format_template
        self.discriminator = discriminator

    @override
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(alias='{self.alias}', format={self.format}, "
            f"format_template='{self.format_template}', discriminator='{self.discriminator}')"
        )


def maybe_transform(
    data: object,
    expected_type: object,
) -> Any | None:
    """Wrapper over `transform()` that allows `None` to be passed.

    See `transform()` for more details.
    """
    if data is None:
        return None
    return transform(data, expected_type)


# Wrapper over _transform_recursive providing fake types
def transform(
    data: _T,
    expected_type: object,
) -> _T:
    """Transform dictionaries based off of type information from the given type, for example:

    ```py
    class Params(TypedDict, total=False):
        card_id: Required[Annotated[str, PropertyInfo(alias="cardID")]]


    transformed = transform({"card_id": "<my card ID>"}, Params)
    # {'cardID': '<my card ID>'}
    ```

    Any keys / data that does not have type information given will be included as is.

    It should be noted that the transformations that this function does are not represented in the type system.
    """
    transformed = _transform_recursive(data, annotation=cast(type, expected_type))
    return cast(_T, transformed)


@lru_cache(maxsize=8096)
def _get_annotated_type(type_: type) -> type | None:
    """If the given type is an `Annotated` type then it is returned, if not `None` is returned.

    This also unwraps the type when applicable, e.g. `Required[Annotated[T, ...]]`
    """
    if is_required_type(type_):
        # Unwrap `Required[Annotated[T, ...]]` to `Annotated[T, ...]`
        type_ = get_args(type_)[0]

    if is_annotated_type(type_):
        return type_

    return None


def _maybe_transform_key(key: str, type_: type) -> str:
    """Transform the given `data` based on the annotations provided in `type_`.

    Note: this function only looks at `Annotated` types that contain `PropertyInfo` metadata.
    """
    annotated_type = _get_annotated_type(type_)
    if annotated_type is None:
        # no `Annotated` definition for this type, no transformation needed
        return key

    # ignore the first argument as it is the actual type
    annotations = get_args(annotated_type)[1:]
    for annotation in annotations:
        if isinstance(annotation, PropertyInfo) and annotation.alias is not None:
            return annotation.alias

    return key


def _no_transform_needed(annotation: type) -> bool:
    return annotation in (float, int)


class _TransformStep(NamedTuple):
    """How a value should be transformed, as decided by `_classify_transform`."""

    kind: str
    type_: type | None = None
    subtypes: tuple[object, ...] = ()
    format_: PropertyFormat | None = None
    format_template: str | None = None


# Steps that carry no per-value payload are shared instances; `_TransformStep` is
# immutable, so this avoids an allocation for the common container fast paths.
_PASSTHROUGH_LIST = _TransformStep("passthrough_list")
_MODEL = _TransformStep("model")


def _is_sequence(data: object, stripped_type: type) -> bool:
    # List[T]
    if is_list_type(stripped_type) and is_list(data):
        return True
    # Iterable[T], but not a bare string
    return is_iterable_type(stripped_type) and is_iterable(data) and not isinstance(data, str)


def _find_format_spec(annotation: type) -> PropertyInfo | None:
    """Return the `PropertyInfo` that applies a `format` to this annotation, if any."""
    annotated_type = _get_annotated_type(annotation)
    if annotated_type is None:
        return None

    # ignore the first argument as it is the actual type
    for meta in get_args(annotated_type)[1:]:
        if isinstance(meta, PropertyInfo) and meta.format is not None:
            return meta

    return None


def _classify_transform(
    data: object, annotation: type, inner_type: type | None
) -> _TransformStep | None:
    """Decide which transformation applies to `data`, shared by the sync and async paths."""
    if inner_type is None:
        inner_type = annotation

    stripped_type = strip_annotated_type(inner_type)
    origin = get_origin(stripped_type) or stripped_type

    if is_typeddict(stripped_type) and is_mapping(data):
        return _TransformStep("typeddict", type_=stripped_type)

    if origin == dict and is_mapping(data):
        return _TransformStep("mapping", type_=get_args(stripped_type)[1])

    if _is_sequence(data, stripped_type):
        # dicts are technically iterable, but it is an iterable on the keys of the dict and is
        # not usually intended as an iterable, so we don't transform it.
        if isinstance(data, dict):
            return None

        seq_inner_type = extract_type_arg(stripped_type, 0)
        if _no_transform_needed(seq_inner_type):
            # for some types there is no need to transform anything, so we can get a small
            # perf boost from skipping that work.
            #
            # but we still need to convert to a list to ensure the data is json-serializable
            return _PASSTHROUGH_LIST

        return _TransformStep("sequence", type_=seq_inner_type)

    if is_union_type(stripped_type):
        return _TransformStep("union", subtypes=get_args(stripped_type))

    if isinstance(data, pydantic.BaseModel):
        return _MODEL

    format_spec = _find_format_spec(annotation)
    if format_spec is not None:
        return _TransformStep(
            "format", format_=format_spec.format, format_template=format_spec.format_template
        )

    return None


def _typeddict_items(
    data: Mapping[str, object], expected_type: type
) -> list[tuple[str, object, type | None]]:
    """Collect (output key, value, annotation) for every field that survives transformation."""
    annotations = get_type_hints(expected_type, include_extras=True)
    items: list[tuple[str, object, type | None]] = []
    for key, value in data.items():
        if not is_given(value):
            # we don't need to include `NotGiven` values here as they'll
            # be stripped out before the request is sent anyway
            continue

        type_ = annotations.get(key)
        if type_ is None:
            # we do not have a type annotation for this field, leave it as is
            items.append((key, value, None))
        else:
            items.append((_maybe_transform_key(key, type_), value, type_))
    return items


def _format_temporal(
    data: object, format_: PropertyFormat, format_template: str | None
) -> tuple[bool, object]:
    """Convert date/datetime values, returning `(handled, converted)`."""
    if not isinstance(data, (date, datetime)):
        return False, None

    if format_ == "iso8601":
        return True, data.isoformat()

    if format_ == "custom" and format_template is not None:
        return True, data.strftime(format_template)

    return False, None


def _encode_base64(binary: str | bytes | None, data: object) -> str:
    if isinstance(binary, str):
        binary = binary.encode()

    if not isinstance(binary, bytes):
        raise RuntimeError(f"Could not read bytes from {data}; Received {type(binary)}")

    return base64.b64encode(binary).decode("ascii")


def _read_base64_binary(data: object) -> str | bytes | None:
    if isinstance(data, pathlib.Path):
        return data.read_bytes()
    if isinstance(data, io.IOBase):
        return data.read()
    return None


def _transform_recursive(
    data: object,
    *,
    annotation: type,
    inner_type: type | None = None,
) -> object:
    """Transform the given data against the expected type.

    Args:
        annotation: The direct type annotation given to the particular piece of data.
            This may or may not be wrapped in metadata types, e.g. `Required[T]`, `Annotated[T, ...]` etc

        inner_type: If applicable, this is the "inside" type. This is useful in certain cases where the outside type
            is a container type such as `List[T]`. In that case `inner_type` should be set to `T` so that each entry in
            the list can be transformed using the metadata from the container type.

            Defaults to the same value as the `annotation` argument.
    """
    step = _classify_transform(data, annotation, inner_type)
    if step is None:
        return data
    return _apply_transform_step(data, annotation, step)


def _apply_transform_step(data: object, annotation: type, step: _TransformStep) -> object:
    kind = step.kind

    if kind == "passthrough_list":
        return data if is_list(data) else list(cast(Iterable[object], data))

    if kind == "typeddict":
        return _transform_typeddict(cast("Mapping[str, object]", data), cast(type, step.type_))

    if kind == "mapping":
        return {
            key: _transform_recursive(value, annotation=cast(type, step.type_))
            for key, value in cast("Mapping[str, object]", data).items()
        }

    if kind == "sequence":
        return [
            _transform_recursive(d, annotation=annotation, inner_type=step.type_)
            for d in cast(Iterable[object], data)
        ]

    if kind == "union":
        for subtype in step.subtypes:
            data = _transform_recursive(data, annotation=annotation, inner_type=cast(type, subtype))
        return data

    if kind == "model":
        return model_dump(cast(pydantic.BaseModel, data), exclude_unset=True, mode="json")

    if kind == "format":
        return _format_data(data, cast(PropertyFormat, step.format_), step.format_template)

    return data


def _format_data(data: object, format_: PropertyFormat, format_template: str | None) -> object:
    handled, converted = _format_temporal(data, format_, format_template)
    if handled:
        return converted

    if format_ == "base64" and is_base64_file_input(data):
        return _encode_base64(_read_base64_binary(data), data)

    return data


def _transform_typeddict(
    data: Mapping[str, object],
    expected_type: type,
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for key, value, type_ in _typeddict_items(data, expected_type):
        result[key] = value if type_ is None else _transform_recursive(value, annotation=type_)
    return result


async def async_maybe_transform(
    data: object,
    expected_type: object,
) -> Any | None:
    """Wrapper over `async_transform()` that allows `None` to be passed.

    See `async_transform()` for more details.
    """
    if data is None:
        return None
    return await async_transform(data, expected_type)


async def async_transform(
    data: _T,
    expected_type: object,
) -> _T:
    """Transform dictionaries based off of type information from the given type, for example:

    ```py
    class Params(TypedDict, total=False):
        card_id: Required[Annotated[str, PropertyInfo(alias="cardID")]]


    transformed = transform({"card_id": "<my card ID>"}, Params)
    # {'cardID': '<my card ID>'}
    ```

    Any keys / data that does not have type information given will be included as is.

    It should be noted that the transformations that this function does are not represented in the type system.
    """
    transformed = await _async_transform_recursive(data, annotation=cast(type, expected_type))
    return cast(_T, transformed)


async def _async_transform_recursive(
    data: object,
    *,
    annotation: type,
    inner_type: type | None = None,
) -> object:
    """Transform the given data against the expected type.

    Args:
        annotation: The direct type annotation given to the particular piece of data.
            This may or may not be wrapped in metadata types, e.g. `Required[T]`, `Annotated[T, ...]` etc

        inner_type: If applicable, this is the "inside" type. This is useful in certain cases where the outside type
            is a container type such as `List[T]`. In that case `inner_type` should be set to `T` so that each entry in
            the list can be transformed using the metadata from the container type.

            Defaults to the same value as the `annotation` argument.
    """
    step = _classify_transform(data, annotation, inner_type)
    if step is None:
        return data
    return await _async_apply_transform_step(data, annotation, step)


async def _async_apply_transform_step(
    data: object, annotation: type, step: _TransformStep
) -> object:
    kind = step.kind

    if kind == "passthrough_list":
        return data if is_list(data) else list(cast(Iterable[object], data))

    if kind == "typeddict":
        return await _async_transform_typeddict(
            cast("Mapping[str, object]", data), cast(type, step.type_)
        )

    if kind == "mapping":
        return {
            key: _transform_recursive(value, annotation=cast(type, step.type_))
            for key, value in cast("Mapping[str, object]", data).items()
        }

    if kind == "sequence":
        return [
            await _async_transform_recursive(d, annotation=annotation, inner_type=step.type_)
            for d in cast(Iterable[object], data)
        ]

    if kind == "union":
        for subtype in step.subtypes:
            data = await _async_transform_recursive(
                data, annotation=annotation, inner_type=cast(type, subtype)
            )
        return data

    if kind == "model":
        return model_dump(cast(pydantic.BaseModel, data), exclude_unset=True, mode="json")

    if kind == "format":
        return await _async_format_data(
            data, cast(PropertyFormat, step.format_), step.format_template
        )

    return data


async def _async_read_base64_binary(data: object) -> str | bytes | None:
    if isinstance(data, pathlib.Path):
        return await anyio.Path(data).read_bytes()
    if isinstance(data, io.IOBase):
        return data.read()
    return None


async def _async_format_data(
    data: object, format_: PropertyFormat, format_template: str | None
) -> object:
    handled, converted = _format_temporal(data, format_, format_template)
    if handled:
        return converted

    if format_ == "base64" and is_base64_file_input(data):
        return _encode_base64(await _async_read_base64_binary(data), data)

    return data


async def _async_transform_typeddict(
    data: Mapping[str, object],
    expected_type: type,
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for key, value, type_ in _typeddict_items(data, expected_type):
        result[key] = (
            value if type_ is None else await _async_transform_recursive(value, annotation=type_)
        )
    return result


@lru_cache(maxsize=8096)
def get_type_hints(
    obj: Any,
    globalns: dict[str, Any] | None = None,
    localns: Mapping[str, Any] | None = None,
    include_extras: bool = False,
) -> dict[str, Any]:
    return _get_type_hints(obj, globalns=globalns, localns=localns, include_extras=include_extras)
