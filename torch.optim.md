# 优化算法接口

## 优化器 Optimizer

在 PyTorch 中，优化器的作用是：**在模型的训练阶段，根据反向传播的梯度，更新模型的可学习参数，从而让损失函数减小。**

本质上，是一个保存了 **模型参数**，**更新规则**，**状态信息** 的对象

常见的优化器有 SGD, RMSprop，Adam 等



**PyTorch 中的优化器**

| 类别         | 优化器                                          |
| ------------ | ----------------------------------------------- |
| SGD系列      | `SGD`                                           |
| 自适应学习率 | `Adagrad`、`Adadelta`、`RMSprop`                |
| Adam系列     | `Adam`、`AdamW`、`NAdam`、`RAdam`、`SparseAdam` |
| 其他经典方法 | `ASGD`、`Rprop`                                 |
| 二阶方法     | `LBFGS`                                         |



### 父类 `torch.optim.Optimizer` 

`Optimizer` 是所有优化器的父类

```
Optimizer
│
├── 参数管理
│   ├── __init__()
│   ├── add_param_group()
│
├── 梯度管理
│   ├── zero_grad()
│
├── 参数更新
│   ├── step()      ← 子类实现
│
├── Checkpoint
│   ├── state_dict()
│   ├── load_state_dict()
│
├── Hook机制
│   ├── register_step_pre_hook()
│   ├── register_step_post_hook()
│   ├── register_state_dict_pre_hook()
│   ├── register_state_dict_post_hook()
│
└── 内部工具函数
```


#### 初始化

```python
def __init__(self, params: ParamsT, defaults: dict[str, Any]) -> None:
    # 记录 PyTorch API 使用情况（统计/调试用途）
    torch._C._log_api_usage_once("python.optimizer")

    # 保存优化器默认超参数
    self.defaults = defaults

    # step() 前后 Hook
    self._optimizer_step_pre_hooks = OrderedDict()
    self._optimizer_step_post_hooks = OrderedDict()

    # state_dict() 前后 Hook
    self._optimizer_state_dict_pre_hooks = OrderedDict()
    self._optimizer_state_dict_post_hooks = OrderedDict()

    # load_state_dict() 前后 Hook
    self._optimizer_load_state_dict_pre_hooks = OrderedDict()
    self._optimizer_load_state_dict_post_hooks = OrderedDict()

    # 给 step() 打补丁，支持 profiler 和 hook
    self._patch_step_function()

    # 参数必须是可迭代对象
    if isinstance(params, torch.Tensor):
        raise TypeError(
            "params argument given to the optimizer should be "
            "an iterable of Tensors or dicts, but got " + torch.typename(params)
        )

    # 保存优化器状态
    # 例如 Adam 的 exp_avg、exp_avg_sq
    self.state: defaultdict[torch.Tensor, Any] = defaultdict(dict)

    # 保存参数组
    self.param_groups: list[dict[str, Any]] = []

    # 转成 list 方便后续处理
    param_groups = list(params)

    # 参数不能为空
    if len(param_groups) == 0:
        raise ValueError("optimizer got an empty parameter list")

    # 如果传入的是 model.parameters()
    # 自动包装成一个参数组
    if not isinstance(param_groups[0], dict):
        param_groups = [{"params": param_groups}]

    # 逐个添加参数组
    for param_group in param_groups:
        self.add_param_group(cast(dict, param_group))

    # CUDA Graph 相关警告标志
    self._warned_capturable_if_run_uncaptured = True
```



#### add_param_group

```python
@torch._disable_dynamo
def add_param_group(self, param_group: dict[str, Any]) -> None:

    # 参数组必须是 dict
    if not isinstance(param_group, dict):
        raise TypeError(f"param_group must be a dict, but got {type(param_group)}")

    # 获取 params
    params = param_group["params"]

    # 单个 Tensor -> 转成 list
    if isinstance(params, torch.Tensor):
        param_group["params"] = [params]

    # 不允许 set（顺序不固定）
    elif isinstance(params, set):
        raise TypeError(
            "optimizer parameters need to be organized in ordered collections"
        )

    # 统一转成 list
    else:
        param_group["params"] = list(params)

    # ----------------------------------------
    # 处理 named_parameters()
    # ("weight", tensor) -> tensor
    # 同时保存 param_names
    # ----------------------------------------

    extracted_param_tensors = []
    extracted_param_names = []

    for param in param_group["params"]:

        if isinstance(param, tuple):
            param_name = param[0]

            extracted_param_names.append(param_name)
            extracted_param_tensors.append(param[1])

        else:
            extracted_param_tensors.append(param)

    param_group["params"] = extracted_param_tensors

    # 保存参数名
    if len(extracted_param_names) != 0:

        if len(extracted_param_names) == len(extracted_param_tensors):
            param_group["param_names"] = extracted_param_names

        else:
            raise ValueError(
                "all optimizer params should be with/without names"
            )

    # 检查每个参数是否合法
    for param in param_group["params"]:

        # 必须是 Tensor
        if not isinstance(param, torch.Tensor):
            raise TypeError(
                "optimizer can only optimize Tensors"
            )

        # 必须是叶子节点
        if not self.defaults.get("differentiable", None) and not (
            param.is_leaf or param.retains_grad
        ):
            raise ValueError(
                "can't optimize a non-leaf Tensor"
            )


    # 填充默认超参数
    # 例如 lr、weight_decay、momentum
    for name, default in self.defaults.items():

        if default is required and name not in param_group:
            raise ValueError(
                f"missing required parameter {name}"
            )

        else:
            param_group.setdefault(name, default)

    # 检查组内是否有重复参数
    params = param_group["params"]

    if len(params) != len(set(params)):
        warnings.warn(
            "duplicate parameters found"
        )

    # 检查是否和已有参数组重复
    param_set: set[torch.Tensor] = set()

    for group in self.param_groups:

        param_set.update(set(group["params"]))

        # 参数组命名方式必须一致
        if ("param_names" in param_group) != ("param_names" in group):

            raise ValueError(
                "all param groups must consistently use names"
            )

    # 同一个参数不能属于多个组
    if not param_set.isdisjoint(set(param_group["params"])):

        raise ValueError(
            "some parameters appear in more than one parameter group"
        )

    # 注册到 Optimizer
    self.param_groups.append(param_group)
```

在对模型不同的可学习参数组设定不同的超参数，例如

```python
optimizer = SGD([
                {'params': model.base.parameters()}, 
                {'params': model.fc.parameters(), 'lr': 1e-3}
            ], lr=1e-2, momentum=0.9)
```



#### step

此方法主要完成一次模型参数更新

基类 `Optimizer` 定义了 step 方法接口，如下所示

```python
def step(self, closure: Callable[[], float] | None = None) -> float | None:

        raise NotImplementedError
```

子类的优化器如 SGD 需要重载 step 方法，以 SGD 为例

```python
def step(self, closure=None):
        loss = None

        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)

                if momentum != 0:
                    state = self.state[p]

                    if "momentum_buffer" not in state:
                        buf = state["momentum_buffer"] = grad.clone()
                    else:
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(grad)

                    grad = buf

                p.add_(grad, alpha=-lr)

        return loss
```

可以看到 `step` 函数函数中有一个 `closure` 传参。普通优化器比如 `SGD` 和 `Adam` 只需要提前算好梯度然后直接调用 `step` 更新参数，但是有些优化器比如 `LBFGS` 一次 `step` 内部可能需要 **多次重新计算 loss 和 gradient** 这时候就需要设置 `closure`，例如

```python
import torch
import torch.nn as nn

x = torch.tensor([[1.0], [2.0], [3.0]])
y = torch.tensor([[2.0], [4.0], [6.0]])

model = nn.Linear(1, 1)

loss_fn = nn.MSELoss()

optimizer = torch.optim.LBFGS(
    model.parameters(),
    lr=0.1
)

def closure():
    optimizer.zero_grad()

    pred = model(x)
    loss = loss_fn(pred, y)

    loss.backward()

    print("loss:", loss.item())
    return loss

optimizer.step(closure)
```



#### zero_grad

```python
 @torch._disable_dynamo
def zero_grad(self, set_to_none: bool = True) -> None:

    foreach = self.defaults.get("foreach", False) or self.defaults.get(
        "fused", False
    )

    if not hasattr(self, "_zero_grad_profile_name"):
        self._patch_step_function()

    per_device_and_dtype_grads: (
        defaultdict[torch.device, defaultdict[torch.dtype, list[torch.Tensor]]]
        | None
    )
    if foreach:
        per_device_and_dtype_grads = defaultdict(lambda: defaultdict(list))
    else:
        per_device_and_dtype_grads = None

    with torch.autograd.profiler.record_function(self._zero_grad_profile_name):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        if p.grad.grad_fn is not None:
                            p.grad.detach_()
                        else:
                            p.grad.requires_grad_(False)
                        if not foreach or p.grad.is_sparse:
                            p.grad.zero_()
                        else:
                            if per_device_and_dtype_grads is None:
                                raise AssertionError(
                                    "Expected per_device_and_dtype_grads to be set"
                                )
                            per_device_and_dtype_grads[p.grad.device][
                                p.grad.dtype
                            ].append(p.grad)
        if foreach:
            if per_device_and_dtype_grads is None:
                raise AssertionError(
                    "Expected per_device_and_dtype_grads to be set"
                )
            for per_dtype_grads in per_device_and_dtype_grads.values():
                for grads in per_dtype_grads.values():
                    torch._foreach_zero_(grads)

```

`zero_grad` 会在下一次 `loss.backward()` 把上一轮留下的梯度清理掉。有两种清空方式：

- `set_to_none=False`

  实际上是 `p.grad.zero_()`

  梯度张量还在，只是里面的值被被设为 0

- `set_to_none=True`

  实际上是 `p.grad = None`

  直接释放了梯度对象





#### state_dict 和 load_state_dict

```python
@torch._disable_dynamo
def state_dict(self) -> StateDict:

    for pre_hook in self._optimizer_state_dict_pre_hooks.values():
        pre_hook(self)

    param_mappings: dict[int, int] = {}
    start_index = 0

    def pack_group(group: dict[str, Any]) -> dict[str, Any]:
        nonlocal start_index
        packed = {k: v for k, v in group.items() if k != "params"}
        param_mappings.update(
            {
                id(p): i
                for i, p in enumerate(group["params"], start_index)
                if id(p) not in param_mappings
            }
        )
        packed["params"] = [param_mappings[id(p)] for p in group["params"]]
        start_index += len(packed["params"])
        return packed

    param_groups = [pack_group(g) for g in self.param_groups]
    packed_state = {
        (param_mappings[id(k)] if isinstance(k, torch.Tensor) else k): v
        for k, v in self.state.items()
    }

    state_dict = {
        "state": packed_state,
        "param_groups": param_groups,
    }

    for post_hook in self._optimizer_state_dict_post_hooks.values():
        hook_result = post_hook(self, state_dict)
        if hook_result is not None:
            state_dict = hook_result
    return state_dict
```



```python
@torch._disable_dynamo
def load_state_dict(self, state_dict: StateDict) -> None:

    state_dict = state_dict.copy()

    for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():
        hook_result = pre_hook(self, state_dict)
        if hook_result is not None:
            state_dict = hook_result

    groups = self.param_groups

    saved_groups = deepcopy(state_dict["param_groups"])

    if len(groups) != len(saved_groups):
        raise ValueError(
            "loaded state dict has a different number of parameter groups"
        )
    param_lens = (len(g["params"]) for g in groups)
    saved_lens = (len(g["params"]) for g in saved_groups)
    if any(
        p_len != s_len for p_len, s_len in zip(param_lens, saved_lens, strict=True)
    ):
        raise ValueError(
            "loaded state dict contains a parameter group "
            "that doesn't match the size of optimizer's group"
        )

    id_map = dict(
        zip(
            chain.from_iterable(g["params"] for g in saved_groups),
            chain.from_iterable(g["params"] for g in groups),
            strict=True,
        )
    )

    def _cast(param, value, param_id=None, param_groups=None, key=None):
        if isinstance(value, torch.Tensor):
            return Optimizer._process_value_according_to_param_policy(
                param,
                value,
                param_id,
                param_groups,
                key,
            )
        elif isinstance(value, dict):
            return {
                k: _cast(
                    param, v, param_id=param_id, param_groups=param_groups, key=k
                )
                for k, v in value.items()
            }
        elif isinstance(value, Iterable):
            return type(value)(
                _cast(param, v, param_id=param_id, param_groups=param_groups)
                for v in value
            )  
        else:
            return value

    state: defaultdict[torch.Tensor, dict[Any, Any]] = defaultdict(dict)
    for k, v in state_dict["state"].items():
        if k in id_map:
            param = id_map[k]
            state[param] = _cast(
                param, v, param_id=k, param_groups=state_dict["param_groups"]
            )
        else:
            state[k] = v

    def update_group(
        group: dict[str, Any], new_group: dict[str, Any]
    ) -> dict[str, Any]:
        new_group["params"] = group["params"]
        if "param_names" in group and "param_names" not in new_group:
            new_group["param_names"] = group["param_names"]
        return new_group

    param_groups = [
        update_group(g, ng) for g, ng in zip(groups, saved_groups, strict=True)
    ]
    self.__setstate__({"state": state, "param_groups": param_groups})

    for post_hook in self._optimizer_load_state_dict_post_hooks.values():
        post_hook(self)

```

`state_dict` 将 optimizer 当前状态打包成普通 dict

会将参数对象映射成编号，和 `param_groups` 一起打包，例如

```python
{
    "state": {
        0: {"step": ..., "exp_avg": ..., "exp_avg_sq": ...},
        1: {"step": ..., "exp_avg": ..., "exp_avg_sq": ...}
    },
    "param_groups": [
        {
            "lr": 0.001,
            "weight_decay": 0.01,
            "params": [0, 1]
        }
    ]
}
```



`load_state_dict` 进行反序列化

加载时，当前 optimizer 里面已经有真实参数

```python
self.param_groups = [
    {"params": [p0, p1]}
]
```

而 checkpoint 里是编号 `"params": [0,1]`，`load_state_dict` 会建立映射然后恢复

```python
self.state[p0] = checkpoint["state"][0]
self.state[p1] = checkpoint["state"][1]
```

同时恢复 `param_groups` 里的超参数



### 常规优化器介绍

#### SGD

```python
torch.optim.SGD(
    params,
    lr=0.001,
    momentum=0,
    dampening=0,
    weight_decay=0,
    nesterov=False,
    *,
    maximize=False,
    foreach=None,
    differentiable=False,
    fused=None
)
```

普通 SGD：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

Momentum：

$$
v_t=\mu v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

Nesterov：

$$
v_t=\mu v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta(g_t+\mu v_t)
$$
#### Adagrad

```python
torch.optim.Adagrad(
    params,
    lr=0.01,
    lr_decay=0,
    weight_decay=0,
    initial_accumulator_value=0,
    eps=1e-10,
    foreach=None,
    *,
    maximize=False,
    differentiable=False,
    fused=None
)
```

$$
G_t=G_{t-1}+g_t^2
$$

$$
\theta_{t+1}=\theta_t-
\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
$$



#### RMSprop

```python
torch.optim.RMSprop(
    params,
    lr=0.01,
    alpha=0.99,
    eps=1e-8,
    weight_decay=0,
    momentum=0,
    centered=False,
    capturable=False,
    foreach=None,
    maximize=False,
    differentiable=False
)
```

$$
v_t=\alpha v_{t-1}+(1-\alpha)g_t^2
$$

$$
\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
$$



#### Adam

```python
torch.optim.Adam(
    params,
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0,
    amsgrad=False,
    *,
    foreach=None,
    maximize=False,
    capturable=False,
    differentiable=False,
    fused=None,
    decoupled_weight_decay=False
)
```

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

偏差修正：

$$
\hat m_t=\frac{m_t}{1-\beta_1^t}
$$

$$
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

更新：

$$
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$


#### AdamW

```python
torch.optim.AdamW(
    params,
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    amsgrad=False,
    *,
    maximize=False,
    foreach=None,
    capturable=False,
    differentiable=False,
    fused=None
)
```

Weight Decay：

$$
\theta_t\leftarrow\theta_t-\eta\lambda\theta_t
$$

Adam 更新：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

$$
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$





## 学习率调节器 lr_scheduler

有了优化器，还需要根据 epoch 来调整学习率，`lr_scheduler` 提供了在训练模型时学习率的调整策略

|           Scheduler           |    中文名称    |
| :---------------------------: | :------------: |
|        `SequentialLR`         |   顺序调度器   |
|          `LinearLR`           |   线性Warmup   |
|      `CosineAnnealingLR`      |    余弦退火    |
|      `ReduceLROnPlateau`      |  性能停滞衰减  |
|           `StepLR`            |    阶梯衰减    |
| `CosineAnnealingWarmRestarts` | 热重启余弦退火 |
|         `OneCycleLR`          | One Cycle策略  |
|         `MultiStepLR`         |   多阶段衰减   |
|          `LambdaLR`           |   自定义调度   |
|        `PolynomialLR`         |   多项式衰减   |
|        `ExponentialLR`        |    指数衰减    |
|         `ConstantLR`          |    常数调度    |
|          `CyclicLR`           |   循环学习率   |
|      `MultiplicativeLR`       |    乘法衰减    |
|      `ChainedScheduler`       |   链式调度器   |



### 基类 `_LRScheduler`

学习率调整类主要的逻辑功能就是每个 epoch 计算参数组的学习率，更新 `optimizer` 对应参数组中的 `lr` 值，从而应用在 `optimizer` 里可学习参数的梯度更新。所有的学习率调整策略的父类是 `torch.optim.lr_scheduler._LRScheduler`，基类 `_LRScheduler` 定义了如下方法：

- `__init__(optimizer, last_epoch=-1)`
   绑定 optimizer，记录初始学习率 `initial_lr`，保存 `base_lrs`，并初始化 scheduler 状态。
- `_initial_step()`
   初始化 `_step_count`，并执行一次初始 `step()`。
- `state_dict()`
   保存 scheduler 状态，不保存 optimizer。
- `load_state_dict(state_dict)`
   恢复 scheduler 状态。
- `get_last_lr()`
   返回最近一次计算得到的学习率。
- `get_lr()`
   计算下一次学习率。
   这是抽象方法，子类必须实现。
- `step(epoch=None)`
   推进 scheduler 一步，通常在 `optimizer.step()` 后调用。
- `_update_lr(epoch=None)`
   真正更新 optimizer 中每个 `param_group["lr"]` 的地方。
- `_LRScheduler`
   只是为了向后兼容，继承自 `LRScheduler`，本身不新增功能。



#### 初始化

```python
def __init__(
    self,
    optimizer: Optimizer,
    last_epoch: int = -1,
) -> None:

    # 检查传入对象必须是 Optimizer
    if not isinstance(optimizer, Optimizer):
        raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")

    # 保存 optimizer，scheduler 后续会修改它的 lr
    self.optimizer = optimizer

    # fresh start：第一次创建 scheduler
    if last_epoch == -1:
        for group in optimizer.param_groups:
            # 记录初始学习率
            initial_lr = group["lr"]

            # 如果 lr 是 Tensor，复制一份，避免引用同一个对象
            if isinstance(initial_lr, Tensor):
                initial_lr = initial_lr.clone()

            # 保存 initial_lr，后续 base_lrs 会用到
            group.setdefault("initial_lr", initial_lr)

    # resume：从 checkpoint 恢复 scheduler
    else:
        for i, group in enumerate(optimizer.param_groups):
            # 恢复时必须已经有 initial_lr
            if "initial_lr" not in group:
                raise KeyError(
                    f"param 'initial_lr' is not specified in param_groups[{i}] when resuming scheduler with last_epoch >= 0.\n"
                    "This typically happens when:\n"
                    "1. You're trying to resume training from a checkpoint but haven't properly loaded the optimizer state\n"
                    "2. You're using last_epoch >= 0 for a fresh training run (not recommended)"
                )

    # 保存所有参数组的初始学习率
    self.base_lrs: list[float | Tensor] = _param_groups_val_list(
        optimizer, "initial_lr"
    )

    # 记录当前 epoch/step 编号
    self.last_epoch = last_epoch

    # 给 optimizer.step() 包一层，用来检测调用顺序
    def patch_track_step_called(opt: Optimizer):

        # 如果已经包过，就不重复处理
        if hasattr(opt.step, "_wrapped_by_lr_sched"):
            return opt.step

        def wrap_step(step_fn):
            # 弱引用 optimizer，避免循环引用
            opt_ref = ref(self.optimizer)

            # 取出原始 step 函数
            func = step_fn.__func__

            @wraps(func)
            def wrapper(*args, **kwargs):
                opt = opt_ref()

                # 标记 optimizer.step() 已被调用
                opt._opt_called = True

                # 调用原始 optimizer.step()
                return func.__get__(opt, opt.__class__)(*args, **kwargs)

            # 标记已经被 scheduler 包装过
            wrapper._wrapped_by_lr_sched = True
            return wrapper

        # 替换 optimizer.step()
        opt.step = wrap_step(opt.step)

    # 执行 patch
    patch_track_step_called(self.optimizer)

    # 初始化 scheduler，并执行一次初始 step
    self._initial_step()
```



#### step

```python
def step(self, epoch: int | None = None) -> None:

    # 第一次正式调用 scheduler.step() 时，检查调用顺序
    if self._step_count == 1:

        # 如果 optimizer.step() 在 scheduler 初始化后被重新覆盖过
        # scheduler 就无法追踪 optimizer.step() 是否被调用
        if not hasattr(self.optimizer.step, "_wrapped_by_lr_sched"):
            warnings.warn(
                "Seems like `optimizer.step()` has been overridden after learning rate scheduler "
                "initialization. Please, make sure to call `optimizer.step()` before "
                "`lr_scheduler.step()`. See more details at "
                "https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate",
                UserWarning,
                stacklevel=2,
            )

        # 如果还没有调用 optimizer.step()
        # 就先调用了 scheduler.step()
        elif not getattr(self.optimizer, "_opt_called", False):
            warnings.warn(
                "Detected call of `lr_scheduler.step()` before `optimizer.step()`. "
                "In PyTorch 1.1.0 and later, you should call them in the opposite order: "
                "`optimizer.step()` before `lr_scheduler.step()`.  Failure to do this "
                "will result in PyTorch skipping the first value of the learning rate schedule. "
                "See more details at "
                "https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate",
                UserWarning,
                stacklevel=2,
            )

    # scheduler 调用次数 +1
    self._step_count += 1

    # epoch 参数已经不推荐使用
    # 现在推荐直接 scheduler.step()
    if epoch is not None:
        warnings.warn(EPOCH_DEPRECATION_WARNING, UserWarning, stacklevel=2)

    # 真正更新学习率
    self._update_lr(epoch)
```



#### get_last_lr, get_lr

（print_lr 已经被废弃）

```python
def get_last_lr(self) -> list[float | Tensor]:
        return self._last_lr

    def get_lr(self) -> list[float | Tensor]:
        raise NotImplementedError

```



#### state_dict, load_state_dict

```python
    def state_dict(self) -> dict[str, Any]:

        return {
            key: value for key, value in self.__dict__.items() if key != "optimizer"
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:

        self.__dict__.update(state_dict)
```

和优化器中的 `state_dict` 和 `load_state_dict` 思路一样，用来保存和重新加载状态信息，也是用字典的形式







## 随机参数平均 swa_utils

`torch.optim.swa_utils` 是 PyTorch 中用于 SWA（**Stochastic Weight Averaging，随机权重平均**）的工具模块，主要用于在训练后期对模型参数做平均，从而提升模型的泛化能力

主要组件：

- `AveragedModel` 

   实现 SWA 算法的权重平均模型

- SWALR: 

  与`AverageModel`配合使用的学习率调整策略

- `update_bn`

  重新计算 BatchNorm 的统计量



#### AveragedModel

这个板块主要完成以下流程：

1. 复制（深拷贝）一份模型
2. 记录进行了多少次平均
3. 每次调用 `update_parameters(model)` 时更新平均模型，第一次调用时直接复制当前模型参数，后续调用就把当前模型参数加入平均
4. 支持两种平均，SWA(普通平均)，EMA(指数滑动平均)
5. （可选）是否平均 buffer（即 running_mean, running_var 等）

```python
class AveragedModel(Module):
    # n_averaged 记录已经平均过多少个模型
    n_averaged: Tensor

    def __init__(
        self,
        model: Module,
        device: int | torch.device | None = None,
        avg_fn: Callable[[Tensor, Tensor, Tensor | int], Tensor] | None = None,
        multi_avg_fn: Callable[[PARAM_LIST, PARAM_LIST, Tensor | int], None] | None = None,
        use_buffers=False,
    ) -> None:
        super().__init__()

        # avg_fn 和 multi_avg_fn 只能二选一
        if avg_fn is not None and multi_avg_fn is not None:
            raise AssertionError(
                "Only one of avg_fn and multi_avg_fn should be provided"
            )

        # 深拷贝原模型，作为 averaged model
        self.module = deepcopy(model)

        # 如果指定 device，就把 averaged model 移到该设备
        if device is not None:
            self.module = self.module.to(device)

        # 注册 buffer，记录已经平均了多少次
        self.register_buffer(
            "n_averaged", torch.tensor(0, dtype=torch.long, device=device)
        )

        # 单参数平均函数
        self.avg_fn = avg_fn

        # 多参数批量平均函数，通常更高效
        self.multi_avg_fn = multi_avg_fn

        # 是否同时平均 buffers，例如 BatchNorm running_mean/running_var
        self.use_buffers = use_buffers

    def forward(self, *args, **kwargs):

        # 前向传播直接调用内部保存的 averaged model
        return self.module(*args, **kwargs)

    def update_parameters(self, model: Module) -> None:

        # 如果 use_buffers=True，同时取 parameters 和 buffers
        # 否则只取 parameters
        self_param = (
            itertools.chain(self.module.parameters(), self.module.buffers())
            if self.use_buffers
            else self.parameters()
        )

        model_param = (
            itertools.chain(model.parameters(), model.buffers())
            if self.use_buffers
            else model.parameters()
        )

        # 保存 detach 后的参数，避免加入计算图
        self_param_detached: list[Tensor | None] = []
        model_param_detached: list[Tensor | None] = []

        # 第一次 update 时，直接复制模型参数
        copy_param = bool(self.n_averaged == 0)

        for p_averaged, p_model in zip(self_param, model_param, strict=False):
            # 当前模型参数 detach，并移动到 averaged model 的设备
            p_model_ = p_model.detach().to(p_averaged.device)

            self_param_detached.append(p_averaged.detach())
            model_param_detached.append(p_model_)

            # 第一次调用时，不做平均，直接复制
            if copy_param:
                p_averaged.detach().copy_(p_model_)

        # 从第二次 update 开始，执行参数平均
        if self.n_averaged > 0:

            # 优先使用 multi_avg_fn，或默认 SWA 多参数平均
            if self.multi_avg_fn is not None or self.avg_fn is None:

                # 按 device 和 dtype 分组，方便 foreach 批量操作
                grouped_tensors = _group_tensors_by_device_and_dtype(
                    [self_param_detached, model_param_detached]
                )

                for (device, _), (
                    [self_params, model_params],
                    _,
                ) in grouped_tensors.items():

                    # 如果用户提供了 multi_avg_fn，就用用户自定义函数
                    if self.multi_avg_fn:
                        self.multi_avg_fn(
                            self_params,
                            model_params,
                            self.n_averaged.to(device),
                        )

                    # 否则如果设备支持 foreach，就使用更快的批量 SWA 更新
                    elif (
                        device is not None
                        and device.type in _get_foreach_kernels_supported_devices()
                    ):
                        multi_avg_fn = get_swa_multi_avg_fn()
                        multi_avg_fn(
                            self_params,
                            model_params,
                            self.n_averaged.to(device)
                        )

                    # 否则逐个参数执行默认 SWA 平均
                    else:
                        avg_fn = get_swa_avg_fn()
                        n_averaged = self.n_averaged.to(device)

                        for p_averaged, p_model in zip(
                            self_params, model_params, strict=True
                        ):
                            p_averaged.copy_(
                                avg_fn(p_averaged, p_model, n_averaged)
                            )

            # 如果用户提供了 avg_fn，就逐个参数调用 avg_fn
            else:
                for p_averaged, p_model in zip(
                    self_param_detached, model_param_detached, strict=True
                ):
                    n_averaged = self.n_averaged.to(p_averaged.device)

                    p_averaged.detach().copy_(
                        self.avg_fn(p_averaged.detach(), p_model, n_averaged)
                    )

        # 如果不平均 buffers，则直接同步当前模型的 buffers
        # 例如 BatchNorm 的 running_mean / running_var
        if not self.use_buffers:
            for b_swa, b_model in zip(
                self.module.buffers(), model.buffers(), strict=True
            ):
                b_swa.detach().copy_(b_model.detach().to(b_swa.device))

        # 平均次数 +1
        self.n_averaged += 1
```





#### update_bn

该函数通过使用 `dataloader` 中的数据，让 SWA 模型重新前向传播一次，从而重新计算 `BatchNorm` 的 `running_mean` 和 `running_var`

```python
@torch.no_grad()
def update_bn(
    loader: Iterable[Any],
    model: Module,
    device: int | torch.device | None = None,
) -> None:

    # 保存所有 BatchNorm 层原来的 momentum
    momenta = {}

    for module in model.modules():

        # 找到 BatchNorm 层
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):

            # 重置 running_mean / running_var
            module.reset_running_stats()

            # 保存原来的 momentum，后面要恢复
            momenta[module] = module.momentum

    # 如果模型里没有 BatchNorm，直接返回
    if not momenta:
        return

    # 保存模型原来的 train/eval 状态
    was_training = model.training

    # 切换到 train 模式
    # 因为 BatchNorm 只有 train 模式才会更新 running statistics
    model.train()

    # 将 momentum 设为 None
    # 表示使用累计平均，而不是指数滑动平均
    for module in momenta:
        module.momentum = None

    # 遍历数据集，用数据重新估计 BatchNorm 统计量
    for input in loader:

        # 如果 loader 返回的是 (data, label)，只取 data
        if isinstance(input, (list, tuple)):
            input = input[0]

        # 移动到指定设备
        if device is not None:
            input = input.to(device)

        # 前向传播即可，不需要 loss/backward
        model(input)

    # 恢复每个 BatchNorm 层原来的 momentum
    for bn_module in momenta:
        bn_module.momentum = momenta[bn_module]

    # 恢复模型原来的 train/eval 状态
    model.train(was_training)
```





#### SWALR

SWALR 是 SWA 阶段专用的学习率调度器

它的作用是：在进入 SWA 训练阶段后，把当前学习率逐渐过渡到指定的 `swa_lr`，然后保持在 `swa_lr` 附近，支持 `cos`，`linear` 两种过渡方式

```python
class SWALR(LRScheduler):

    def __init__(
        self,
        optimizer: Optimizer,
        swa_lr: float,
        anneal_epochs=10,
        anneal_strategy: Literal["cos", "linear"] = "cos",
        last_epoch=-1,
    ) -> None:

        # 将 swa_lr 格式化成和 optimizer.param_groups 对应的列表
        swa_lrs = _format_param("swa_lr", optimizer, swa_lr)

        # 给每个参数组保存对应的 swa_lr
        for swa_lr, group in zip(swa_lrs, optimizer.param_groups, strict=True):
            group["swa_lr"] = swa_lr

        # 检查退火策略，只支持 cos 或 linear
        if anneal_strategy not in ["cos", "linear"]:
            raise ValueError(
                "anneal_strategy must by one of 'cos' or 'linear', "
                f"instead got {anneal_strategy}"
            )

        # 设置退火函数
        self._set_anneal_func(anneal_strategy)

        # 检查退火 epoch 数是否合法
        if not isinstance(anneal_epochs, int) or anneal_epochs < 0:
            raise ValueError(
                f"anneal_epochs must be equal or greater than 0, got {anneal_epochs}"
            )

        # 保存退火持续时间
        self.anneal_epochs = anneal_epochs

        # 调用 LRScheduler 父类初始化
        super().__init__(optimizer, last_epoch)

    @staticmethod
    def _linear_anneal(t):
        # 线性退火：alpha = t
        return t

    @staticmethod
    def _cosine_anneal(t):
        # 余弦退火：alpha 从 0 平滑增长到 1
        return (1 - math.cos(math.pi * t)) / 2

    @staticmethod
    def _get_initial_lr(lr, swa_lr, alpha):
        # 根据当前 lr、swa_lr 和 alpha 反推出初始 lr
        if alpha == 1:
            return swa_lr
        return (lr - alpha * swa_lr) / (1 - alpha)

    @override
    def get_lr(self):

        # 如果用户手动调用 get_lr()，给出警告
        # 正常应该用 get_last_lr()
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
                stacklevel=2,
            )

        # 当前 scheduler step
        step = self._step_count - 1

        # 如果 anneal_epochs=0，直接切换到 swa_lr
        if self.anneal_epochs == 0:
            step = max(1, step)

        # 计算上一步的退火比例 prev_alpha
        prev_t = max(0, min(1, (step - 1) / max(1, self.anneal_epochs)))
        prev_alpha = self.anneal_func(prev_t)

        # 反推出上一阶段的初始 lr
        prev_lrs = [
            self._get_initial_lr(group["lr"], group["swa_lr"], prev_alpha)
            for group in self.optimizer.param_groups
        ]

        # 计算当前退火比例 alpha
        t = max(0, min(1, step / max(1, self.anneal_epochs)))
        alpha = self.anneal_func(t)

        # 当前 lr = swa_lr 和初始 lr 的插值
        return [
            group["swa_lr"] * alpha + lr * (1 - alpha)
            for group, lr in zip(self.optimizer.param_groups, prev_lrs, strict=True)
        ]

    def _set_anneal_func(self, anneal_strategy: Literal["cos", "linear"]) -> None:
        # 保存退火策略名称
        self._anneal_strategy = anneal_strategy

        # 根据策略选择退火函数
        if anneal_strategy == "cos":
            self.anneal_func = self._cosine_anneal
        else:
            self.anneal_func = self._linear_anneal

    @override
    def state_dict(self) -> dict[str, Any]:

        # 保存 scheduler 状态
        # 不保存 optimizer 和 anneal_func
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("optimizer", "anneal_func")
        }

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:

        # 恢复普通状态
        self.__dict__.update(state_dict)

        # 根据保存的策略名重新恢复 anneal_func
        self._set_anneal_func(self._anneal_strategy)
```

