target triple = "dxil-ms-dx"
%Handle = type {ptr}
%Bind = type {i32,i32,i32,i8}
%Props = type {i32,i32}
%Ret = type {float,float,float,float,i32}
declare %Handle @dx.op.createHandleFromBinding(i32,%Bind,i32,i1)
declare %Handle @dx.op.annotateHandle(i32,%Handle,%Props)
declare %Ret @dx.op.rawBufferLoad.f32(i32,%Handle,i32,i32,i8,i32)
declare void @consume(i32,i32,i32)

define void @main(i32 %p) {
  %binding = call %Handle @dx.op.createHandleFromBinding(i32 217,%Bind {i32 0,i32 0,i32 2,i8 0},i32 0,i1 false)
  %h = call %Handle @dx.op.annotateHandle(i32 216,%Handle %binding,%Props {i32 11,i32 0})
  %null = call %Ret @dx.op.rawBufferLoad.f32(i32 139,%Handle %h,i32 16384,i32 undef,i8 1,i32 4)
  %nf = extractvalue %Ret %null,0
  %nv = bitcast float %nf to i32
  %row = shl i32 %p,3
  %offset = add i32 %row,16384
  %pair = call %Ret @dx.op.rawBufferLoad.f32(i32 139,%Handle %h,i32 %offset,i32 undef,i8 3,i32 4)
  %x = extractvalue %Ret %pair,0
  %y = extractvalue %Ret %pair,1
  %view = bitcast float %x to i32
  %start = bitcast float %y to i32
  call void @consume(i32 %view,i32 %start,i32 %nv)
  ret void
}
