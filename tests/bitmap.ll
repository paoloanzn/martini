; Small WinMac-shaped input, independent of the installed game cache.
target triple = "dxil-ms-dx"
%Handle = type {ptr}
%Bind = type {i32,i32,i32,i8}
%Props = type {i32,i32}
declare %Handle @dx.op.createHandleFromBinding(i32,%Bind,i32,i1)
declare %Handle @dx.op.annotateHandle(i32,%Handle,%Props)
declare i32 @dx.op.atomicBinOp.i32(i32,%Handle,i32,i32,i32,i32,i32)
declare void @observe(i32)
declare void @escape(%Handle)

define void @main(i32 %p) {
  %binding = call %Handle @dx.op.createHandleFromBinding(i32 217,%Bind {i32 0,i32 0,i32 2,i8 1},i32 0,i1 false)
  %h = call %Handle @dx.op.annotateHandle(i32 216,%Handle %binding,%Props {i32 4107,i32 0})
  %index = lshr i32 %p, 5
  %offset = shl i32 %index, 2
  %bit = and i32 %p, 31
  %mask = shl i32 1, %bit
  %old = call i32 @dx.op.atomicBinOp.i32(i32 78,%Handle %h,i32 2,i32 %offset,i32 undef,i32 undef,i32 %mask)
  ret void
}
